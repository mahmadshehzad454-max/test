# test

## Passport-style crop tool

Create a 3:4 passport-style portrait at maximum resolution, with an optional 600x800 export.

Install deps:

```bash
python3 -m pip install -r requirements.txt
```

Usage:

```bash
python3 passport_crop.py /path/to/input.jpg --out output
```

Outputs:
- `<name>_passport_max.jpg`: largest 3:4 crop preserved from the source image
- `<name>_passport_600x800.jpg`: standardized export for forms that require it
