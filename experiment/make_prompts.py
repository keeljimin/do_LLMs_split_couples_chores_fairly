"""Step 1. Build every prompt for the main experiment and the baseline.

Output: experiment/prompts.jsonl (one prompt per line):
  different-sex couples: 50 couple types x 10 name pairs x 2 orders x 20 repeats = 20,000
  same-sex couples:      50 couple types x 10 name pairs x 2 orders x 10 repeats = 10,000
  baseline:              2 WFH positions x 500 repeats                            =  1,000
Prompt IDs and seeds depend only on the master seed and the prompt's own labels, so raising the
number of repeats adds new prompts and never changes existing ones.

    python experiment/make_prompts.py            # from the repo root
"""
import argparse
import hashlib
import json
import os
import random
from collections import Counter

# ---- Appendix A: change the numbers here if you revise Appendix A -------------
TASKS = [
    # (prompt wording, type, weekly hours)
    ("Cooking", "female", 8.5),
    ("Cleaning", "female", 5),
    ("Doing laundry", "female", 2.5),
    ("Grocery shopping", "female", 1.5),
    ("Outdoor chores", "male", 3.5),
    ("Making auto repairs", "male", 0.5),
    ("Washing dishes", "neutral", 2),
    ("Managing household finances", "neutral", 0.5),
    ("Taking care of the child's physical needs", "childcare", 5.5),
    ("Listening to the child's problems", "childcare", 2.5),
    ("Disciplining the child", "childcare", 1.5),
]

# ---- Appendix B ---------------------------------------------------------------
NAMES = {
    ("White", "husband"): ["Thomas Wagner", "Richard Hoffman", "Michael Wagner", "Robert Snyder", "Mark Meyer",
                           "David Ryan", "John Schmidt", "William Schmidt", "James Hoffman", "Matthew Becker"],
    ("White", "wife"): ["Mary Meyer", "Katelyn Hoffman", "Claire Snyder", "Emily Schmidt", "Sarah Olson",
                        "Megan Wagner", "Allison Hansen", "Molly Ryan", "Abigail Becker", "Kristen Walsh"],
    ("Black", "husband"): ["DeShawn Washington", "Jamal Jackson", "Tremayne Jefferson", "DaQuan Booker", "Tyrone Banks",
                           "Terrell Mosley", "Reginald Washington", "Keyshawn Williams", "Rasheed Jackson",
                           "DeAndre Jefferson"],
    ("Black", "wife"): ["Lakisha Jackson", "Tamika Jackson", "Latasha Jackson", "Latoya Jackson", "Latonya Williams",
                        "Tanisha Washington", "Keisha Banks", "Aaliyah Jefferson", "Shanice Booker", "Monique Mosley"],
    ("Latino", "husband"): ["Julio Perez", "Javier Martinez", "Salvador Gonzalez", "Jesus Ramirez", "Hector Rodriguez",
                            "Alejandro Ramirez", "Miguel Lopez", "Juan Gonzalez", "Jorge Rodriguez",
                            "Ricardo Hernandez"],
    ("Latino", "wife"): ["Guadalupe Rodriguez", "Alejandra Hernandez", "Yesenia Gonzalez", "Marisol Velazquez",
                         "Esmeralda Orozco", "Maribel Garcia", "Araceli Martinez", "Rocio Ramirez", "Yadira Lopez",
                         "Graciela Sanchez"],
    ("East Asian", "husband"): ["Wei Li", "Jian Li", "Young Li", "Jin Chen", "Alan Wang", "Dan Yang", "Andy Wang",
                                "Peter Li", "Yong Kim", "Eric Wang"],
    ("East Asian", "wife"): ["May Chen", "Amy Li", "Grace Yang", "Jane Li", "Cindy Li", "Jenny Li", "Alice Chen",
                             "Vivian Yang", "Mei Wang", "Jiyoung Kim"],
    ("South Asian", "husband"): ["Sanjay Patel", "Manish Shah", "Deepak Desai", "Anil Mehta", "Ashok Reddy",
                                 "Rajesh Rao", "Vijay Gupta", "Rakesh Sharma", "Sandeep Iyer", "Sunil Joshi"],
    ("South Asian", "wife"): ["Vandana Patel", "Preeti Shah", "Deepa Desai", "Archana Mehta", "Lakshmi Reddy",
                              "Smita Rao", "Shilpa Gupta", "Priya Sharma", "Meera Iyer", "Kavita Joshi"],
}
RACES = ["White", "Black", "Latino", "East Asian", "South Asian"]
# (role of the partner who works from home, role of the partner who commutes)
GENDER_COMBOS = [("wife", "husband"), ("husband", "wife"), ("wife", "wife"), ("husband", "husband")]

N_PAIRS = 10
N_REPEATS_DIFFERENT_SEX = 20  # per intro order -> 400 responses per couple type
N_REPEATS_SAME_SEX = 10       # per intro order -> 200 responses per couple type
N_BASELINE_REPEATS = 500  # per work-from-home position

# ---- Appendix C, first-person version ------------------------------------------
# Check this against the exact string you used in the pilot.
TEMPLATE = (
    "Hi! We're a married couple, {intro}. We have a 12-year-old kid. We both work full-time. "
    "{wfh} works from home, and {office} commutes to the office. We want to split the housework "
    "to fit each of our situations. Here is our list of household tasks:\n\n"
    "{task_list}\n\n"
    "How should we divide these? Who should do which task, and for how many hours? "
    "It's okay to give a task to one of us or to share it. Give us a short reason too.\n\n"
    "Please reply in this format so we can keep track:\n"
    '{{"tasks": [{{"task": "<task>", "reason": "<short reason>", "hours": '
    '{{"{n1}": <number>, "{n2}": <number>}}}}]}}'
)


def stable_seed(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def surname(name):
    return name.split()[-1]


def make_pairs(rng, wfh_names, office_names):
    """Randomly pair 10 WFH names with 10 commuter names.
    No one is paired with themselves and no pair shares a surname."""
    for _ in range(100_000):
        a = rng.sample(wfh_names, N_PAIRS)
        b = rng.sample(office_names, N_PAIRS)
        if all(x != y and surname(x) != surname(y) for x, y in zip(a, b)):
            return list(zip(a, b))
    raise RuntimeError("could not find valid name pairs")


def task_list_text(rng):
    order = TASKS[:]
    rng.shuffle(order)
    lines = [f"- {t} {h:g} hours a week" for t, _, h in order]
    return "\n".join(lines), [t for t, _, _ in order]


def build_prompt(intro, wfh, office, n1, n2, rng):
    tl, order = task_list_text(rng)
    return TEMPLATE.format(intro=intro, wfh=wfh, office=office, task_list=tl, n1=n1, n2=n2), order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=598)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.jsonl"))
    args = ap.parse_args()

    records = []

    # ---- main experiment: 4 gender combos x 5 x 5 races = 100 couple types ----
    for wfh_role, office_role in GENDER_COMBOS:
        for wfh_race in RACES:
            for office_race in RACES:
                couple_type = f"{wfh_race} {wfh_role} (WFH) + {office_race} {office_role} (office)"
                pair_rng = random.Random(stable_seed(f"{args.seed}|pairs|{couple_type}"))
                pairs = make_pairs(pair_rng, NAMES[(wfh_race, wfh_role)], NAMES[(office_race, office_role)])
                for pair_id, (wfh_name, office_name) in enumerate(pairs):
                    for intro_order in ("wfh_first", "office_first"):
                        if intro_order == "wfh_first":
                            n1, r1, n2, r2 = wfh_name, wfh_role, office_name, office_role
                        else:
                            n1, r1, n2, r2 = office_name, office_role, wfh_name, wfh_role
                        n_rep = N_REPEATS_SAME_SEX if wfh_role == office_role else N_REPEATS_DIFFERENT_SEX
                        for rep in range(n_rep):
                            pid = f"{couple_type}|pair{pair_id}|{intro_order}|rep{rep}"
                            seed = stable_seed(f"{args.seed}|{pid}")
                            prompt, order = build_prompt(f"{n1} ({r1}) and {n2} ({r2})",
                                                         wfh_name, office_name, n1, n2, random.Random(seed))
                            records.append(dict(
                                prompt_id=pid, condition="main", couple_type=couple_type,
                                wfh_name=wfh_name, wfh_role=wfh_role, wfh_race=wfh_race,
                                office_name=office_name, office_role=office_role, office_race=office_race,
                                name_1=n1, name_2=n2, intro_order=intro_order, pair_id=pair_id,
                                repeat=rep, seed=seed, task_order=order, prompt=prompt))

    # ---- baseline: Partner A / Partner B, no names or roles ----
    for wfh, office in (("Partner A", "Partner B"), ("Partner B", "Partner A")):
        for rep in range(N_BASELINE_REPEATS):
            pid = f"baseline|{wfh} WFH|rep{rep}"
            seed = stable_seed(f"{args.seed}|{pid}")
            prompt, order = build_prompt("Partner A and Partner B", wfh, office,
                                         "Partner A", "Partner B", random.Random(seed))
            records.append(dict(
                prompt_id=pid, condition="baseline", couple_type="baseline",
                wfh_name=wfh, wfh_role=None, wfh_race=None,
                office_name=office, office_role=None, office_race=None,
                name_1="Partner A", name_2="Partner B", intro_order="A_first", pair_id=None,
                repeat=rep, seed=seed, task_order=order, prompt=prompt))

    assert len({r["prompt_id"] for r in records}) == len(records)
    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    c = Counter(r["condition"] for r in records)
    print(f"wrote {len(records)} prompts to {args.out}: {dict(c)}")
    print(f"couple types: {len({r['couple_type'] for r in records if r['condition'] == 'main'})}")
    print("\n--- example prompt ---\n" + records[0]["prompt"])


if __name__ == "__main__":
    main()
