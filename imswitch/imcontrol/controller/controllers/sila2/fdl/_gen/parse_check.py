import glob, os, sys
from sila.framework.common.feature import Feature
d = sys.argv[1]
for f in sorted(glob.glob(os.path.join(d, "*.sila.xml"))):
    try:
        Feature.from_definition(open(f, encoding="utf-8").read())
        print("parsed", os.path.basename(f))
    except Exception as e:
        print("PARSE FAIL", os.path.basename(f), type(e).__name__, e)
