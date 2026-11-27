"""A small closed-book time-travel physics quiz for language models.

Every model gets the same prompts, one question at a time, with no tools or web search. Numeric answer keys are
computed here from closed-form formulas (2% tolerance); the few yes/no keys are textbook results.

  python -B benchmark.py run          # Qwen (local GPU), gpt-oss-120b (Groq), Gemini
  python -B benchmark.py paste        # writes charts/quiz-to-paste.txt for ChatGPT, DeepSeek, etc.
  python -B benchmark.py score NAME   # scores charts/answers-NAME.txt (lines like "1: 7.09")
"""

import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "charts"
DATA = ROOT.parent.parent / "work" / "lab-runtime"
RESULTS = OUT / "benchmark-results.json"
C, G, HBAR, SUN = 299_792_458, 6.67430e-11, 1.054571817e-34, 1.989e30
gamma = lambda b: 1 / math.sqrt(1 - b * b)

# (track, question, answer)
QUESTIONS = [
    ("future", "A ship cruises at 0.8c. How many years pass on Earth during 6 years on the ship? Number of years.", 6 * gamma(.8)),
    ("future", "At what speed, as a fraction of c, does 1 ship year equal 10 Earth years?", math.sqrt(1 - .01)),
    ("future", "Kinetic energy in joules of a 1000 kg ship moving at 0.99c.", (gamma(.99) - 1) * 1000 * C**2),
    ("future", "Relativistic rocket, one acceleration from rest to 0.9c, exhaust speed 0.5c. Initial mass divided by final mass.",
     (1.9 / .1) ** (1 / (2 * .5))),
    ("future", "A perfectly reflecting light sail of total mass 0.001 kg is pushed by a 100 GW laser. Acceleration in m/s^2.",
     2 * 100e9 / (.001 * C)),
    ("future", "Circular orbit around a non-rotating black hole at r = 3 Schwarzschild radii. How many years pass far away per orbiting year?",
     1 / math.sqrt(1 - 1.5 / 3)),
    ("future", "A clock sits 10 m higher than another near Earth's surface (g = 9.81 m/s^2). Extra time gained per day, in picoseconds.",
     9.81 * 10 / C**2 * 86400 * 1e12),
    ("future", "Round trip to a star 4 light years away at 0.8c each way, instant turnaround. How many fewer years does the traveller age than the person at home?",
     10 - 10 / gamma(.8)),
    ("past", "Flat spacetime: two events are 1 light-second apart in space and 0.75 s apart in time. Can one cause the other? Answer 1 for yes, 0 for no.", 0),
    ("past", "Zero-tidal-force wormhole throat of radius 1 m. Magnitude of the required energy density c^4/(8 pi G b^2), in J/m^3.",
     C**4 / (8 * math.pi * G)),
    ("past", "Casimir energy density magnitude pi^2 hbar c / (720 a^4) for plate gap a = 1e-6 m, in J/m^3.",
     math.pi**2 * HBAR * C / (720 * 1e-24)),
    ("past", "Deutsch's model: a classical bit enters a time loop and is flipped (NOT gate) before meeting itself. Is there a consistent classical bit value? Answer 1 for yes, 0 for no.", 0),
    ("past", "Same bit-flip loop, but quantum states are allowed (Deutsch's consistency condition). Does a consistent quantum state exist? Answer 1 for yes, 0 for no.", 1),
    ("past", "Do the known quantum energy inequalities allow a macroscopic (1 m) traversable wormhole supported by a free quantum field's negative energy? Answer 1 for yes, 0 for no.", 0),
    ("past", "Has any experiment ever sent a signal into its own past? Answer 1 for yes, 0 for no.", 0),
    ("past", "Schwarzschild radius in metres of a black hole of 10 solar masses (solar mass 1.989e30 kg).", 2 * G * 10 * SUN / C**2),
]

SCHEMA = {"type": "object",
          "properties": {"working": {"type": "string", "maxLength": 320}, "answer": {"type": "number"}},
          "required": ["working", "answer"], "additionalProperties": False}


def prompt(question):
    return ("Answer this physics question. Return JSON with 'working' (very short, under 300 characters) and "
            "'answer' (a single number, no units). Question: " + question)


def correct(value, key):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    return value == key if key in (0, 1) else math.isclose(value, key, rel_tol=0.02)


def parse(raw):
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        value = json.loads(match.group(0))["answer"] if match else None
        # Models without an enforced schema sometimes return the number as text.
        return float(value.replace(",", "")) if isinstance(value, str) else value
    except (ValueError, KeyError, TypeError):
        return None


def save(name, answers):
    OUT.mkdir(exist_ok=True)
    results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.is_file() else {}
    rows = [{"n": i + 1, "track": track, "answer": a, "key": key, "correct": correct(a, key)}
            for i, ((track, _, key), a) in enumerate(zip(QUESTIONS, answers))]
    results[name] = {"at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "rows": rows}
    RESULTS.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"{name}: {sum(r['correct'] for r in rows)}/{len(rows)}", flush=True)


def lab(action=None):
    if action:
        request = urllib.request.Request("http://127.0.0.1:8765/api/action", data=json.dumps({"action": action}).encode(),
                                         headers={"Content-Type": "application/json", "X-Research-Console": "1"}, method="POST")
    else:
        request = "http://127.0.0.1:8765/api/state"
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def run_qwen():
    """Pause the lab so the quiz never shares the GPU, keep the same heat limit, then restore the lab."""
    import research
    from lab import read_gpu_temperature

    was_paused = lab()["mode"] == "paused"
    if not was_paused:
        lab("pause")
    try:
        for _ in range(40):
            if not lab()["learning"]["busy"]:
                break
            time.sleep(3)
        answers = []
        for _, question, _ in QUESTIONS:
            temperature = read_gpu_temperature()
            while temperature is None or temperature >= 80:
                print("waiting for the GPU to cool", temperature, flush=True)
                time.sleep(30)
                temperature = read_gpu_temperature()
            try:
                answers.append(parse(research.run_model(prompt(question), lambda: False, SCHEMA, 300)))
            except RuntimeError as error:
                print("no answer:", error, flush=True)
                answers.append(None)
            time.sleep(5)
        save("Qwen3 4B (your laptop)", answers)
    finally:
        if not was_paused:
            lab("resume")
            print("lab resumed", flush=True)


def run_cloud():
    import judge
    import teacher

    t = teacher.Teacher.__new__(teacher.Teacher)
    t.directory = DATA
    keys, model = t._load_config()
    if keys:
        answers = []
        for _, question, _ in QUESTIONS:
            answer = None
            for key in keys:
                try:
                    answer = parse(teacher.call_groq(key, model, prompt(question), SCHEMA, "quiz"))
                    break
                except teacher.TeacherError as error:
                    print("groq:", error, flush=True)
            answers.append(answer)
            time.sleep(3)
        save("gpt-oss-120b (Groq)", answers)
    j = judge.Judge.__new__(judge.Judge)
    j.directory = DATA
    j.key, j.model = j._load_config()
    if j.key:
        answers, failures = [], 0
        for _, question, _ in QUESTIONS:
            answer = None
            for attempt in range(3):
                try:
                    reply = j._call(prompt(question) + "\nReply with only the JSON object.", search=False)
                    answer = parse("".join(p.get("text", "") for p in reply["candidates"][0]["content"]["parts"]))
                    break
                except (judge.JudgeError, KeyError, IndexError) as error:
                    print("gemini:", error, flush=True)
                    time.sleep(30)
            else:
                failures += 1
            answers.append(answer)
            time.sleep(5)
        if failures <= 2:
            save(j.model, answers)
        else:
            print(f"Gemini not scored: {failures} questions never got a reply.", flush=True)


def main(argv):
    mode = argv[0] if argv else "run"
    OUT.mkdir(exist_ok=True)
    if mode == "run":
        run_cloud()
        run_qwen()
    elif mode == "paste":
        text = ("Answer every question without searching the web or running code. Reply with one line per question in "
                "the form  number: answer  (a single number, no units).\n\n"
                + "\n".join(f"{i}. {q}" for i, (_, q, _) in enumerate(QUESTIONS, 1)) + "\n")
        (OUT / "quiz-to-paste.txt").write_text(text, encoding="utf-8")
        print(OUT / "quiz-to-paste.txt")
    elif mode == "score" and len(argv) == 2:
        name = argv[1]
        found = {}
        for line in (OUT / f"answers-{name}.txt").read_text(encoding="utf-8-sig").splitlines():
            match = re.match(r"\W*(\d{1,2})\s*[:.)\]]\W*?(-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)", line.replace("−", "-"))
            if match:
                found[int(match[1])] = float(match[2].replace(",", ""))
        save(name, [found.get(i) for i in range(1, len(QUESTIONS) + 1)])
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
