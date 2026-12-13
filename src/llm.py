import json, os, re, subprocess
def haiku(prompt, timeout=900):
    """One Claude Haiku call through the Claude Code CLI; returns the first JSON value in the reply."""
    for _ in range(3):
        try:
            r = subprocess.run(["claude", "-p", "--model", "haiku", "--strict-mcp-config"], input=prompt, capture_output=True,
                               text=True, timeout=timeout, cwd=os.environ.get("LABEL_CWD", "/tmp"))
        except subprocess.TimeoutExpired:
            continue
        m = re.search(r"(\[.*\]|\{.*\})", r.stdout, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
    raise RuntimeError("no JSON from haiku")
