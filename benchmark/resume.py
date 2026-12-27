#!/usr/bin/env python3

import sys

import benchmark as benchmark_runner


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    has_resume_option = any(
        argument == "--resume" or argument.startswith("--resume=")
        for argument in arguments
    )
    if not has_resume_option:
        arguments.insert(0, "--resume")
    return benchmark_runner.main(arguments)


if __name__ == "__main__":
    sys.exit(main())
