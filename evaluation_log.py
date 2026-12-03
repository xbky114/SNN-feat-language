"""File logs shared by the detection evaluation commands."""
from contextlib import contextmanager
import json


@contextmanager
def evaluation_log(output_dir, filename, args):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / filename).open("w", encoding="utf-8") as log:
        print("args=" + json.dumps(vars(args), default=str, sort_keys=True), file=log, flush=True)
        yield log
