"""
Generates a synthetic 'Mobile App Usage & Screen Time' dataset that mirrors
the structure described in the project README (10,000 records, ~34 features,
covering session duration, app category, time-of-day, and digital-wellbeing
indicators).

Five latent behavioral archetypes are baked into the generation process so
that the clustering (CO5) and classification (CO6) stages have real,
recoverable structure to find -- exactly like a real-world dataset would.
NOTE: This is synthetic data. No real users, no privacy/ethics concerns.
"""
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 10000

ARCHETYPES = [
    "Late-Night Fragmented Scroller",
    "Productivity Power User",
    "Casual Balanced User",
    "Binge Gamer",
    "Digital Minimalist",
]
ARCHETYPE_WEIGHTS = [0.24, 0.18, 0.28, 0.16, 0.14]

GENDERS = ["Male", "Female", "Non-binary"]
DEVICES = ["Android", "iOS"]


def _clip(x, lo, hi):
    return np.clip(x, lo, hi)


def generate_dataset(n=N, seed=42):
    rng = np.random.default_rng(seed)
    archetype = rng.choice(ARCHETYPES, size=n, p=ARCHETYPE_WEIGHTS)

    rows = []
    for arc in archetype:
        age = int(_clip(rng.normal(27, 8), 13, 70))
        gender = rng.choice(GENDERS, p=[0.47, 0.47, 0.06])
        device = rng.choice(DEVICES, p=[0.65, 0.35])

        if arc == "Late-Night Fragmented Scroller":
            n_sessions = _clip(rng.normal(28, 6), 12, 60)
            avg_dur = _clip(rng.normal(3.5, 1.2), 0.5, 10)
            peak_hour = _clip(rng.normal(23.5, 1.3), 0, 23.99) % 24
            late_night_min = _clip(rng.normal(95, 25), 10, 220)
            morning_min = _clip(rng.normal(15, 8), 0, 60)
            notif = _clip(rng.normal(140, 30), 30, 260)
            unlocks = _clip(rng.normal(90, 20), 20, 180)
            switches = _clip(rng.normal(60, 15), 10, 140)
            gap = _clip(rng.normal(6, 2), 1, 20)
            n_apps = _clip(rng.normal(70, 15), 20, 140)
            cat = dict(social=0.55, game=0.10, prod=0.05, ent=0.15, edu=0.03, comm=0.07, shop=0.03, util=0.02)
            wellbeing = _clip(rng.normal(35, 10), 0, 100)
            self_ctrl = _clip(rng.normal(30, 10), 0, 100)
            stress = _clip(rng.normal(65, 15), 0, 100)
            sleep_hrs = _clip(rng.normal(5.4, 0.9), 3, 9)
            before_bed = _clip(rng.normal(70, 20), 5, 150)
            exercise = _clip(rng.normal(12, 8), 0, 60)
            satisfaction = _clip(rng.normal(45, 12), 0, 100)
            weekend_ratio = _clip(rng.normal(1.15, 0.2), 0.5, 2.5)

        elif arc == "Productivity Power User":
            n_sessions = _clip(rng.normal(9, 3), 3, 20)
            avg_dur = _clip(rng.normal(22, 6), 8, 45)
            peak_hour = _clip(rng.normal(11, 2.5), 0, 23.99) % 24
            late_night_min = _clip(rng.normal(8, 6), 0, 40)
            morning_min = _clip(rng.normal(55, 18), 5, 120)
            notif = _clip(rng.normal(45, 15), 5, 100)
            unlocks = _clip(rng.normal(28, 8), 8, 60)
            switches = _clip(rng.normal(18, 6), 4, 45)
            gap = _clip(rng.normal(35, 10), 10, 90)
            n_apps = _clip(rng.normal(45, 12), 15, 90)
            cat = dict(social=0.08, game=0.02, prod=0.55, ent=0.05, edu=0.12, comm=0.12, shop=0.02, util=0.04)
            wellbeing = _clip(rng.normal(75, 10), 30, 100)
            self_ctrl = _clip(rng.normal(78, 10), 30, 100)
            stress = _clip(rng.normal(48, 15), 0, 100)
            sleep_hrs = _clip(rng.normal(7.1, 0.7), 4, 9.5)
            before_bed = _clip(rng.normal(15, 8), 0, 60)
            exercise = _clip(rng.normal(35, 15), 0, 90)
            satisfaction = _clip(rng.normal(72, 12), 0, 100)
            weekend_ratio = _clip(rng.normal(0.55, 0.15), 0.1, 1.2)

        elif arc == "Casual Balanced User":
            n_sessions = _clip(rng.normal(14, 4), 5, 30)
            avg_dur = _clip(rng.normal(9, 3), 2, 20)
            peak_hour = _clip(rng.normal(18, 3), 0, 23.99) % 24
            late_night_min = _clip(rng.normal(25, 12), 0, 80)
            morning_min = _clip(rng.normal(30, 12), 0, 80)
            notif = _clip(rng.normal(70, 20), 15, 150)
            unlocks = _clip(rng.normal(45, 12), 10, 100)
            switches = _clip(rng.normal(30, 10), 5, 70)
            gap = _clip(rng.normal(18, 6), 5, 50)
            n_apps = _clip(rng.normal(55, 15), 15, 110)
            cat = dict(social=0.28, game=0.15, prod=0.15, ent=0.18, edu=0.06, comm=0.10, shop=0.05, util=0.03)
            wellbeing = _clip(rng.normal(60, 12), 20, 100)
            self_ctrl = _clip(rng.normal(58, 12), 20, 100)
            stress = _clip(rng.normal(50, 15), 0, 100)
            sleep_hrs = _clip(rng.normal(6.8, 0.8), 4, 9.5)
            before_bed = _clip(rng.normal(35, 15), 0, 90)
            exercise = _clip(rng.normal(25, 12), 0, 80)
            satisfaction = _clip(rng.normal(62, 13), 0, 100)
            weekend_ratio = _clip(rng.normal(1.3, 0.25), 0.5, 2.5)

        elif arc == "Binge Gamer":
            n_sessions = _clip(rng.normal(6, 2), 2, 14)
            avg_dur = _clip(rng.normal(48, 15), 15, 120)
            peak_hour = _clip(rng.normal(20.5, 2), 0, 23.99) % 24
            late_night_min = _clip(rng.normal(60, 25), 0, 180)
            morning_min = _clip(rng.normal(10, 8), 0, 50)
            notif = _clip(rng.normal(55, 18), 10, 130)
            unlocks = _clip(rng.normal(22, 8), 5, 60)
            switches = _clip(rng.normal(12, 5), 2, 35)
            gap = _clip(rng.normal(50, 20), 10, 140)
            n_apps = _clip(rng.normal(35, 12), 10, 80)
            cat = dict(social=0.10, game=0.62, prod=0.03, ent=0.14, edu=0.02, comm=0.05, shop=0.02, util=0.02)
            wellbeing = _clip(rng.normal(42, 12), 0, 100)
            self_ctrl = _clip(rng.normal(38, 12), 0, 100)
            stress = _clip(rng.normal(46, 16), 0, 100)
            sleep_hrs = _clip(rng.normal(6.2, 1.0), 3, 9)
            before_bed = _clip(rng.normal(45, 20), 0, 120)
            exercise = _clip(rng.normal(18, 10), 0, 70)
            satisfaction = _clip(rng.normal(58, 14), 0, 100)
            weekend_ratio = _clip(rng.normal(1.6, 0.3), 0.6, 3.0)

        else:  # Digital Minimalist
            n_sessions = _clip(rng.normal(5, 2), 1, 12)
            avg_dur = _clip(rng.normal(4, 2), 0.5, 12)
            peak_hour = _clip(rng.normal(13, 4), 0, 23.99) % 24
            late_night_min = _clip(rng.normal(5, 4), 0, 25)
            morning_min = _clip(rng.normal(12, 6), 0, 40)
            notif = _clip(rng.normal(20, 8), 2, 55)
            unlocks = _clip(rng.normal(14, 6), 3, 40)
            switches = _clip(rng.normal(8, 4), 1, 25)
            gap = _clip(rng.normal(60, 25), 15, 160)
            n_apps = _clip(rng.normal(20, 8), 5, 50)
            cat = dict(social=0.15, game=0.08, prod=0.20, ent=0.15, edu=0.15, comm=0.15, shop=0.06, util=0.06)
            wellbeing = _clip(rng.normal(85, 8), 50, 100)
            self_ctrl = _clip(rng.normal(88, 8), 50, 100)
            stress = _clip(rng.normal(32, 12), 0, 100)
            sleep_hrs = _clip(rng.normal(7.6, 0.6), 5.5, 9.5)
            before_bed = _clip(rng.normal(8, 6), 0, 40)
            exercise = _clip(rng.normal(40, 15), 0, 100)
            satisfaction = _clip(rng.normal(80, 10), 0, 100)
            weekend_ratio = _clip(rng.normal(1.0, 0.2), 0.4, 2.0)

        cat_noise = rng.dirichlet(np.array(list(cat.values())) * 25)
        cat_keys = list(cat.keys())

        total_screen_time = n_sessions * avg_dur
        longest = _clip(avg_dur * rng.uniform(1.6, 3.2), avg_dur, avg_dur * 4)
        shortest = _clip(avg_dur * rng.uniform(0.15, 0.5), 0.1, avg_dur)

        # binge-risk: composite latent score used later as a regression/label target
        binge_risk = _clip(
            0.30 * (100 - self_ctrl) / 100
            + 0.25 * (late_night_min / 220)
            + 0.20 * (100 - wellbeing) / 100
            + 0.15 * (before_bed / 150)
            + 0.10 * (longest / 120),
            0, 1,
        ) * 100
        binge_risk = _clip(binge_risk + rng.normal(0, 5), 0, 100)

        rows.append(dict(
            age=age,
            gender=gender,
            device_type=device,
            num_sessions_per_day=round(n_sessions, 1),
            avg_session_duration_min=round(avg_dur, 2),
            longest_session_min=round(longest, 2),
            shortest_session_min=round(shortest, 2),
            total_screen_time_min=round(total_screen_time, 2),
            num_unlocks=round(unlocks, 1),
            num_notifications=round(notif, 1),
            app_switch_count=round(switches, 1),
            avg_session_gap_min=round(gap, 1),
            num_apps_installed=round(n_apps, 1),
            peak_usage_hour=round(peak_hour, 2),
            late_night_usage_min=round(late_night_min, 1),
            morning_usage_min=round(morning_min, 1),
            weekend_weekday_ratio=round(weekend_ratio, 2),
            social_media_ratio=round(cat_noise[cat_keys.index("social")], 3),
            gaming_ratio=round(cat_noise[cat_keys.index("game")], 3),
            productivity_ratio=round(cat_noise[cat_keys.index("prod")], 3),
            entertainment_ratio=round(cat_noise[cat_keys.index("ent")], 3),
            education_ratio=round(cat_noise[cat_keys.index("edu")], 3),
            communication_ratio=round(cat_noise[cat_keys.index("comm")], 3),
            shopping_ratio=round(cat_noise[cat_keys.index("shop")], 3),
            utilities_ratio=round(cat_noise[cat_keys.index("util")], 3),
            digital_wellbeing_score=round(wellbeing, 1),
            self_control_rating=round(self_ctrl, 1),
            stress_level=round(stress, 1),
            sleep_duration_hrs=round(sleep_hrs, 2),
            screen_time_before_bed_min=round(before_bed, 1),
            exercise_minutes=round(exercise, 1),
            user_satisfaction_score=round(satisfaction, 1),
            binge_risk_score=round(binge_risk, 1),
            true_archetype=arc,  # ground truth, kept ONLY for validation, not used as a model feature
        ))

    df = pd.DataFrame(rows)
    df.insert(0, "user_id", [f"U{100000+i}" for i in range(n)])
    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv(os.path.join(PROJECT_ROOT, "data/mobile_usage.csv"), index=False)
    print(df.shape)
    print(df.dtypes.value_counts())
    print(df["true_archetype"].value_counts())
