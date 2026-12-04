import json
path = "runs/responsive_pointer/20261204-174120/observations.jsonl"
for line in open(path, encoding="utf-8"):
    record = json.loads(line)
    if record.get("label") == "zoom-0.80":
        for key in ("failure", "failures", "click_point", "before_state", "after_state",
                    "screen_point", "device_point", "probe", "plan"):
            value = record.get(key)
            if key == "plan" and value:
                value = {k: value[k] for k in ("start", "end", "steps", "max_step_distance")}
            print(key, "=", value)
        print("viewport =", record["viewport"])
