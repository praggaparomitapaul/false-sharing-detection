"""Compare pass warnings with the EXPECT comments in fs_test.c."""
import re, sys
src, warn, opt = sys.argv[1], sys.argv[2], sys.argv[3]
tests = []  # (num, expect_flag, first_line, last_line)
lines = open(src).read().splitlines()
for i, l in enumerate(lines, 1):
    m = re.match(r"/\* (\d+)\. EXPECT (NO FLAG|FLAG)", l)
    if m:
        if tests: tests[-1][3] = i - 1
        tests.append([int(m.group(1)), m.group(2) == "FLAG", i, len(lines)])
hits = {}
for l in open(warn):
    if l.startswith("FSWARN,"):
        f = l.strip().split(",")
        line, rule, high = int(f[3]), f[5], f[10]
        for t in tests:
            if t[2] <= line <= t[3]:
                hits.setdefault(t[0], []).append("%s@%d%s" % (rule, line, " (high)" if high == "1" else ""))
ok = 0
print("--- unit test -%s ---" % opt)
for num, exp, a, b in tests:
    got = num in hits
    res = "PASS" if got == exp else "FAIL"
    ok += got == exp
    print("  test %d  expect %-7s got %-7s %s  %s" % (num, "FLAG" if exp else "NO FLAG",
          "FLAG" if got else "NO FLAG", res, "; ".join(hits.get(num, []))))
print("  %d/%d as expected" % (ok, len(tests)))
