"""Web demo of the line validator: draw paths in the browser, watch the policy.

Run: python -m robot_nav.marl_line_web   then open http://localhost:8765
"""
import argparse
import threading
import webbrowser
from pathlib import Path

from robot_nav.validate.runner import (DEFAULT_CHECKPOINTS, DEFAULT_WORLD, World,
                                       checkpoint_name, load_actor, resolve_checkpoint)
from robot_nav.validate.web import ValidatorService, make_server


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="checkpoint name (e.g. IGA-line) or actor .pth path "
                        "(default: newest actor checkpoint in --checkpoint-dir)")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--world", type=Path, default=DEFAULT_WORLD)
    parser.add_argument("--host", default="127.0.0.1",
                        help="use 0.0.0.0 to show the demo on other devices on your network")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, help="seed for reproducible random scenes")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    parser.add_argument("--device", default="cpu")
    config = parser.parse_args(args)

    world = World.load(config.world)
    try:
        path = resolve_checkpoint(config.model, config.checkpoint_dir)
        actor = load_actor(path, world.state_dim, config.device)
        label = checkpoint_name(path)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    service = ValidatorService(actor, world, label, config.device, config.seed, path=path,
                               checkpoint_dir=config.checkpoint_dir)
    try:
        server = make_server(service, config.host, config.port)
    except OSError as error:
        parser.error(f"Cannot listen on {config.host}:{config.port} ({error.strerror})")
    url = f"http://{'localhost' if config.host in ('127.0.0.1', '0.0.0.0') else config.host}:{config.port}"
    print(f"Line validator ({label}) at {url}  —  Ctrl+C to stop", flush=True)
    if not config.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.stop()
        server.server_close()


if __name__ == "__main__":
    main()
