"""Generate the single 4-approach intersection (1 lane/approach, 300 m arms)."""
import subprocess, sys, os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "net")
os.makedirs(out, exist_ok=True)
subprocess.check_call(["netgenerate", "--grid", "--grid.x-number", "1", "--grid.y-number", "1",
    "--grid.length", "300", "--grid.attach-length", "300", "--default-junction-type", "priority",
    "--tls.set", "A0", "--default.lanenumber", "1", "--no-turnarounds", "true",
    "--output-file", os.path.join(out, "one.net.xml")])
