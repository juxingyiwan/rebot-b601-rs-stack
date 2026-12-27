"""Select the configured bus; selection is not hardware authorization."""
import re


def socketcan_channel(config):
    port = config.port
    if config.can_adapter != 'socketcan' or not isinstance(port, str) or re.fullmatch(r'can[0-9]+', port) is None:
        raise ValueError('B601 feedback requires an explicit SocketCAN interface')
    return port
