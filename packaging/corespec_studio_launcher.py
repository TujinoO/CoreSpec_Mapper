import sys
from corespec_mapper.studio.app import main

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        from corespec_mapper.studio.self_test import run

        raise SystemExit(run(sys.argv[2]))
    raise SystemExit(main())
