"""Compatibility entry: network failures now end the episode without retry."""
from test_p0_episode_loop import run
import json
if __name__ == "__main__":print(json.dumps([run(c) for c in ("network_drop","network_deadline")]))
