"""``python -m embedded_programs.compilers schema.json compiled.pt``."""
import argparse
import json
from pathlib import Path

from embedded_programs.compilers.solver_compiler import compile_program


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('schema', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    compiled = compile_program(json.loads(args.schema.read_text()))
    compiled.save(args.output)
    print(f"Compiled {compiled.schema['task']}: {len(compiled.tensors)} fixed tensors -> {args.output}")


if __name__ == '__main__':
    main()
