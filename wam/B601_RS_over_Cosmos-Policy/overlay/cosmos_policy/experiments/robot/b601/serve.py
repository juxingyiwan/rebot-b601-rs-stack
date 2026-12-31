"""Loopback B601-RS pure real-robot policy server."""
import argparse
from collections import OrderedDict
import hashlib
import json
import os
import socket
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

if __package__:
    from .wire import MAX_BODY, SCHEMA, decode_request
else:
    from wire import MAX_BODY, SCHEMA, decode_request


def select_task(manifest, requested=None):
    tasks = {episode["task"] for episode in manifest["episodes"]}
    if requested is not None:
        if requested not in tasks:
            raise ValueError("Requested task is absent from the loaded bundle")
        return requested
    if len(tasks) != 1:
        raise ValueError("Specify --task for a bundle containing multiple tasks")
    return next(iter(tasks))


class PolicyBusy(RuntimeError):pass
class RequestConflict(ValueError):pass


class ResponseCache:
    """Serialize inference and replay completed requests after a lost response."""
    def __init__(self,capacity=128):
        self.capacity=capacity;self.responses=OrderedDict();self.lock=threading.Lock()

    def resolve(self,request_id,digest,predict,validate=None):
        if not self.lock.acquire(blocking=False):raise PolicyBusy('Policy busy; retry the same request')
        try:
            if validate: validate()
            if request_id in self.responses:
                previous,response=self.responses[request_id]
                if previous!=digest:raise RequestConflict('Request ID reused with different observation or settings')
                self.responses.move_to_end(request_id)
                return {**response,'response_cached':True}
            response={**predict(),'response_cached':False}
            # Store BEFORE writing to the socket: a broken connection must not lose the result.
            self.responses[request_id]=(digest,response)
            while len(self.responses)>self.capacity:self.responses.popitem(last=False)
            return dict(response)
        finally:self.lock.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--host", default=os.environ.get("POLICY_SERVER_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("POLICY_SERVER_PORT") or "0"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--replay-data", help="Optional validation data for startup replay/compile checks")
    parser.add_argument("--task", help="Task from the bundle; inferred for a single-task bundle")
    parser.add_argument("--compile-net", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--print-config", action="store_true", help="Preview resolved arguments without loading model or opening a port")
    parser.add_argument('--denoising-steps',type=int,choices=(1,2,3,5),default=5)
    args = parser.parse_args()
    if args.compile_net and not args.replay_data:
        parser.error("--compile-net requires --replay-data for equivalence checks")
    if args.print_config:
        print(json.dumps(vars(args), indent=2))
        return
    manifest = json.loads((Path(args.bundle) / "manifest.json").read_text())
    task = select_task(manifest, args.task)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    bundle = json.loads((Path(args.bundle) / "bundle.json").read_text())
    model_sha256 = bundle["files_sha256"]["model.pt"]
    from cosmos_policy.experiments.robot.b601.policy import B601Policy
    import torch
    policy = B601Policy.from_bundle(args.bundle)
    policy.model.eval()
    for p in policy.model.parameters():
        p.requires_grad_(False)
    optimization = dict(requested=args.compile_net, enabled=False)
    if args.replay_data:
        # Save a deterministic in-process reference BEFORE serving HTTP requests.
        from cosmos_policy.datasets.b601_dataset import B601Dataset
        dataset = B601Dataset(args.replay_data, split="val")
        raw = dataset.load_episode(0)
        obs = {"primary_image": raw["primary"][0], "wrist_image": raw["wrist"][0], "proprio": raw["proprio"][0]}
        reference = policy.predict(obs, task, seed=1, steps=args.denoising_steps)
        torch.cuda.synchronize()
        np.savez(output / "replay_reference.npz", **obs, actions=reference["actions"],denoising_steps=args.denoising_steps)
        if args.compile_net:
            original_net=policy.model.net
            try:
                import torch._inductor.config
                torch._inductor.config.compile_threads=2
                examples=[]
                for frame in (0,len(raw['proprio'])//2,len(raw['proprio'])-1):
                    sample=dict(primary_image=raw['primary'][frame],wrist_image=raw['wrist'][frame],proprio=raw['proprio'][frame])
                    examples.append((sample,np.array(policy.predict(sample,task,seed=1,steps=args.denoising_steps)['actions'],copy=True)))
                policy.model.net=torch.compile(original_net,mode='reduce-overhead',fullgraph=False)
                errors=[]
                for sample,expected in examples:
                    actual=policy.predict(sample,task,seed=1,steps=args.denoising_steps)['actions']
                    errors.append(float(np.max(np.abs(actual-expected))))
                    np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=1e-5)
                optimization.update(enabled=True,max_action_errors=errors)
            except Exception as exc:
                policy.model.net=original_net
                optimization.update(error=type(exc).__name__+': '+str(exc))
                torch.cuda.empty_cache()
            print(json.dumps({'optimization':optimization}),flush=True)
        del reference, dataset, raw
    response_cache = ResponseCache()
    from cosmos_policy.experiments.robot.b601.wam_prediction import request_options,predict_payload
    metadata = dict(wam_protocol=1,wam_horizon_steps=16,schema=SCHEMA, model_sha256=model_sha256, bundle=args.bundle,
                    action_shape=[16, 7], task=task, denoising_steps=args.denoising_steps,allowed_denoising_steps=[1,2,3,5],state_units="physical_motor_degrees",
                    action_units="recorded_commands_before_driver_sign_and_gripper_scale", ready=True,
                    transport=dict(http_version='1.1',keep_alive=True,gzip_requests=True,
                                   same_request_replay=True,response_cache_entries=128),optimization=optimization)
    (output / "server_metadata.json").write_text(json.dumps(metadata, indent=2))

    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'

        def setup(self):
            super().setup()
            self.connection.settimeout(60)
            self.connection.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)

        def respond(self, code, body):
            raw = json.dumps(body, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == '/health':
                return self.respond(200, {**metadata, 'adapter_version': 'base'})
            self.respond(404, {'error':'Unknown endpoint'})

        def do_POST(self):
            if self.path != "/act":
                self.close_connection=True
                return self.respond(404, {"error": "Unknown endpoint"})
            received=time.monotonic()
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MAX_BODY:
                    self.close_connection=True
                    return self.respond(413, {"error": "Invalid request size"})
                raw_body=self.rfile.read(size)
                if len(raw_body)!=size:raise ValueError('Incomplete request')
                read_finished=time.monotonic()
                encoding=self.headers.get('Content-Encoding','identity')
                if encoding=='gzip':
                    decoder=zlib.decompressobj(16+zlib.MAX_WBITS)
                    raw_body=decoder.decompress(raw_body,MAX_BODY+1)
                    if len(raw_body)>MAX_BODY or not decoder.eof or decoder.unused_data:
                        raise ValueError('Invalid or oversized compressed request')
                elif encoding!='identity':raise ValueError('Unsupported content encoding')
                body = json.loads(raw_body)
                obs = decode_request(body,allowed_steps=(1,2,3,5),allowed_tasks=(task,))
            except (ValueError, TypeError, KeyError, OSError, zlib.error) as e:
                self.close_connection=True
                return self.respond(400, {"error": str(e)})
            try:request_options(body)
            except ValueError as exc:return self.respond(400,{'error':str(exc)})
            expected_version = body.get('adapter_version', 'base')
            def predict_once():
                if expected_version != 'base':
                    raise RequestConflict('Only the base policy checkpoint is served by this endpoint')
                started = time.monotonic()
                result = policy.predict(obs, body["task"], seed=body["seed"], steps=body["steps"])
                wam=predict_payload(policy,result,body)
                torch.cuda.synchronize()
                response = dict(schema=SCHEMA, request_id=body["request_id"], captured_at=body["captured_at"],
                                model_sha256=model_sha256,
                                adapter_version=expected_version, actions=result["actions"].tolist(),
                                inference_seconds=time.monotonic()-started,
                                denoising_steps=body['steps'],
                                request_read_seconds=read_finished-received,
                                request_decode_seconds=started-read_finished,
                                request_bytes=size,connection_id=self.client_address[1])
                if wam is not None:response['wam']=wam
                logged=dict(response)
                if wam is not None:logged['wam']={k:v for k,v in wam.items() if k not in ('primary_image','wrist_image')}
                with (output / "requests.jsonl").open("a") as f:
                    f.write(json.dumps({**logged, "received_at": time.time(), "proprio": obs["proprio"].tolist(),
                                        "rgb_sha256": {k: hashlib.sha256(obs[k].tobytes()).hexdigest()
                                                       for k in ("primary_image", "wrist_image")}})+"\n")
                del result
                return response
            def validate_version():
                if expected_version != 'base':
                    raise RequestConflict('Adapter version mismatch')
            try:
                response=response_cache.resolve(body['request_id'],hashlib.sha256(raw_body).hexdigest(),predict_once,validate=validate_version)
                self.respond(200,response)
            except PolicyBusy as e:
                self.respond(409,{'error':str(e),'retryable':True})
            except RequestConflict as e:
                self.respond(409,{'error':str(e),'retryable':False})
            except (BrokenPipeError,ConnectionResetError,TimeoutError):
                self.close_connection=True
            except Exception as e:
                self.respond(500, {"error": type(e).__name__ + ": " + str(e)})

    import ipaddress
    if args.host != "localhost":
        try:
            is_loop = ipaddress.ip_address(args.host).is_loopback
        except ValueError:
            is_loop = False
        if not is_loop:
            raise SystemExit("ERROR: Policy server must bind to localhost or a loopback address.")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    bound_host, bound_port = httpd.server_address[:2]
    print(json.dumps({"listening": f"{bound_host}:{bound_port}", **metadata}), flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
