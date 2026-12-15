"""python -m maya_fast.server <maya3.server args>: apply the MAYA_FAST patches, then run the stock server unchanged."""
import sys

import maya_fast


def main():
    done = maya_fast.apply()
    print(f"[maya_fast] patches: {','.join(done) or 'none'}", file=sys.stderr, flush=True)
    from maya3 import server
    server.main()


if __name__ == "__main__":
    main()
