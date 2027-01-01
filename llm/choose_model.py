import argparse, json
from llm.settings import SETTINGS

def choose_model(task: str = "general", prefer_arabic: bool = False) -> str:
    if prefer_arabic or task in {"churn_ar", "json_extract", "general"}:
        return SETTINGS.default_model
    return SETTINGS.fallback_model

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="general")
    p.add_argument("--arabic", action="store_true")
    a = p.parse_args()
    print(json.dumps({"selected_model": choose_model(a.task, a.arabic), "base_url": SETTINGS.base_url, "keep_alive": SETTINGS.keep_alive}))
