# Fork detector v2 on Qwen3 0.6B and GSM8K.
#
# Goal: predict, from what the model computes at a hesitation point, how much swapping its top word
# for its 2nd word changes the chance of a right final answer (the fork effect).
#
# Data
#   screening   up to 400 questions x 16 normal answers (temperature 0.7)
#   labelled    120 mixed outcome questions x up to 25 hesitation points, 4 forced replays per word
#   free rows   hesitation points in normal answers of mixed outcome questions, the sampler's own pick
#   dense       8 random positions per normal answer, tagged with whether that answer ended right
#   final test  last run's 40 questions, 1,005 points, 16 replays per word (embedded below)
# Features per point (145): odds (7), word types (10), state before the choice (PCA 64),
#   state after the 2nd word minus state after the top word (PCA 64), at the best of 4 layers
# Models
#   success models mu(state after a word) -> chance of a right answer, logistic, cross fitted by question
#   free rows become doubly robust effect estimates using mu and the sampler's known chance
#   detectors are ridge regressions, variants V1 to V6 below
import os, re, sys, json, time, random, subprocess, zlib, base64, io

def _needs_install():
    try:
        import transformers, datasets  # noqa: F401
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        return (major, minor) < (4, 51)
    except Exception:
        return True
if not os.environ.get("FORK_SMOKE") and _needs_install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51", "datasets"], check=False)

import numpy as np, pandas as pd, torch

CFG = dict(MODEL="Qwen/Qwen3-0.6B", SCREEN_MAX=400, SCREEN_CHUNK=40, SAMPLES=16, ACC_LO=0.2, ACC_HI=0.8,
           N_LAB_Q=120, MAX_POS=25, R=4, MIN_ALT_P=0.05, FREE_PER_ANSWER=12, DENSE_PER_ANSWER=8,
           MAX_NEW=320, TEMP=0.7, BATCH=64, FBATCH=32, LAYERS=(8, 14, 20, 28), PCA=64, SEED=0,
           FORK_THETA=0.5, FORK_TVD=0.5, BUDGET_H=9.0, SCREEN_BUDGET_H=1.0)
PASS = dict(min_auc=0.65, min_gain_over_v1=0.05)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
SMOKE = bool(os.environ.get("FORK_SMOKE"))
if SMOKE:
    CFG.update(SCREEN_MAX=40, SCREEN_CHUNK=20, SAMPLES=4, ACC_LO=0.0, ACC_HI=1.0, N_LAB_Q=10, MAX_POS=6, R=2,
               MIN_ALT_P=0.0, FREE_PER_ANSWER=4, DENSE_PER_ANSWER=4, MAX_NEW=24, BATCH=16, FBATCH=8,
               LAYERS=(4, 8), PCA=8, BUDGET_H=1.0, SCREEN_BUDGET_H=0.3, FORK_THETA=0.3)
random.seed(CFG["SEED"]); np.random.seed(CFG["SEED"]); torch.manual_seed(CFG["SEED"])
RNG = np.random.default_rng(CFG["SEED"])
T0 = time.time()
def hours(): return (time.time() - T0) / 3600
def log(msg): print(f"[{hours()*60:7.1f} min] {msg}", flush=True)

TEST_B64 = "eNqFXdnOJjduvc+z1G+UdulpAgOZzBgJMsnESF4/JA9VJUqsDuB2G+YprZTE/fvrH9d//XH9ef359/+8fv93+vtvf/nz9+vP//mX61///o9/++d//PHXv/2J//z9P/77f//yj3+6r3DRn3iFet2/3fQnFvoftxDClWq8Sqv6v39LYaXmq8Z8hUSE4JD7lUdt7aq5+ohYr3TnK0XuNvR2AtqV7/uKBPjxEakSaFwpFB09QErNBOhRRvl8XgEIACSZXQ7oISeBLPR8lUJL0GMJ3EGVSSz956KTzGMss0BDE1NlBjyTn6eNdRIlXSHQGHWe50KVeoXGC/qOcaRlGm2d5/0MVL9umGS4a2ncwj7JRpPMlVd7SP/97SBMyJBlDjFQN+8kTDf9pmWipQr9nqN4aVm+L2FZo/XTQrwQB4bhLlFv0kCv0n046R17FFLrlwug1kemufZ3BIZXaO6dJpdiuvz5hZtZ/uaxxnOGgRm53bRHIYV+kgOYQPb5IFKfJUWaYWzFodLe1cC8nOy3tGUXtSn7Jkv3M/lGd1cAQ/iC+eNd2TlxBjBzxavRvN4z9n5OLAPGwS2gzT+HiCHU8cOdqZ1k4u7Rr5ju9IUoxDW0QCHdPbz7uwCo+VoTzaR1d5R1YHVrKn1dBewfMHRIMrFJwiFLWwvM4cSlzCMvfz+HkBE90UoHmQs2IS2LSKsXSr9pk1Op5XraXwdATeeYmBeWLhZykWssFp/a+Ts+QO8dsDZuufNdI4shPht8lp4ODJnYgDgplXbHa7sMhT75FzN9B2kaif0aUdj5R5v/TS8SIafEzBKjtwch8SqGRncl+ABT6Ov3eS50KLG1+S4t2xSKt8zBIGSVDf056QBUsCtf2X4TPcqhuYkn/TYiTZHPK07ucWrpxIMSBq23odN3vCJyKnV6zwozjc88LRI9TGG9i58zzZiES4GvzHN4DKD7OEd+20O93/f7ebYYUnmRlOHmgVvHMWR5dKcMvzI14NkObT1OS+tBLg09i8HwopAT7lFskr1zhN7AinyiHz57nixZpqpTDDUuu2immG5pgA/+j4/gp7nqLGT24bf76aLwUdA5HLQmTcsgf3AEFmpVimEws0H0aPdc7vtXEJohSR1B+eHnfNcERSsVc528cDRCI2kyy4cNw0KmtzzRHqSWPwZBF46IaAMHHkwwp9mrEWzqIoFNCHEpryFts6zPskYhTLHIbI/pPdDrpueoH4eIGIjkw3o816DRMeIDjmfxofHJmIfveYi0Qzk1NJqbTgyJfOHhCd19GjdDMm0c7R5LvYeowvQhQm8PzRF6ma4np+Mh2AcgB2OR9NYv6cohMZRut3CPsMvDAqi4+NLYb06hvtK2PzK62sOznNutw/TErDZyu5IjY8nSNB1gTusznRYInal69yknWVGR6fQKh16JJeWC1knktYWejbiUggOpwhgqkfdgbw9ByN0k7OGwHo0RSlPnrdyHydSAExFrGPtTymS6eLOIDMnw9hwjQxLuT/AJvm9vA/VVvW7bMwnCvVd0/4ysL5+SINxufslJ2twkGRk5Pxu0yu3OY+MxIU95cAo699Y8HUR8nx4eXD8fzIF8otdTJ0tyL9y3fRXxWLzneN0IviFyq93I1gYgGL0ggnSpu9AfxezokuSUVaVaP0s4A8xB+yT4Ikosw9RsBflytUfNNtckE4K25z7nDCC9pTaSqkhUGOPyMXyJZrpzynvhWABYZj02z+FmMtYi3e3+6IAGz/JpqD0V5zEQCN/Yd/m4QgSRtQEVw91W6qr112jeDAE086zo6XpOOENEGZBn5bA8MDlBtouZPjolPEHMNa8xfw2UpiFLGkJZ7hH5aw41gW37qOk+9FLZ2nvubSg+QGTqdJ3PgVBZluBOeg7+RDLktFFr/tg1VpunjHMuVSmP/rjc2AbRdH64GHa277f7CrMEv8i5u8YmZGKWTGoRiy4/HxCWIwPdKnIVbq8xAFEv0hxPeRqIJNdS0hv20TdArPO9dSTEqvIfqeg3rt25hG1pP7IYIpamEK5NpgDADnHbREBg/8gpeuopIGxv4+FKMz9eR2l2YnXEZawkMkVZkfNRAj3i4KgyH/fP8WrFdIo+oENiTs67DHrDnsbsXEJgia5TaEU4fr9kBFR0hJAUDq4jcVc2q5TsXrkAMfP1NpfKWwxSE9NIwUpEfd36PntKzWP/zlvSSARX+dpSR1A19aAEkpB6bfEVAFZiuD/sRUqO5qZ/qHJpvgdyV+6FDGOwfpqMaCF0Ou9kOxD5F00vNL6saE/6qpOu3+IBKninq1X5BDDkmK67YcYWkgjWpoGHu4DI68zDMQLiOh3+XHM7ebZS0k1Yn1W35KGt58sfINkKWJWK7tf0DjAlxDj7tmMXFYcfvpYfTrIN4Nl91Ty7c1lkr0dLWvcMY7Z8bjaVFQdW5e4yVrPPiyALoFiYSRE9rlgA+GbhtXuZzsyu8mGkN/mZ/PZ5JwSxe1+NmJY5qF02DutTEZzdb2rh7kamtx0R3/IupDoWSFwbaY8Z+aub/nbzwYc9HKYhyA7PUcibhGmm2ouKN6tg2vmZWU7v+sgLLapecOdcPFuBgDLEflxHLkJMMvocuoAhK9iaZ0YXQHh0l+ONAH0sFudN5MFM+KwTN5CG3TzRDKAkWsbyTr5vBAB50TfOPrrIqaKLfnWR0IVq8udEUsMQdbWOPkgHXiSrsvBjmBvK4h1J9XS4v4eRYTdO8lAcnfB7SecWl8fPx1qUKKNYjG2GWh5u/BpnEf2Ne1itOCC1D5WIr8tVAFxEESFNhoUKveqhQibTUSa/HfxzuwouiLGw6tF6uIVHE0SVTXAEYqplw1EigOD7utBZx0j2CwOYqZ3SPnrKCkDjfZgOIRyLkZZDE88W8LaA/CqXQspmprusA0hYPZSb/w8IKH46F7PLQmcLYipJzAojn/tcVA/iHT2ItS8HaaM1sXelzUwH0nisOAet31Ajt++CvOJCs6ab1yMmCLGfPw5RH1OfY3dsGQAQ2as4JI2rQ6gk9N0iY8Zedq0ACPhLl+3aRxDqNKb8HBq/IowD3RtkOG16rx8DMk+/0mPHPkdJYs+Q16zfKewvj65mcDyAyQyU+WPahc4+6quhgS2V9XSdq1rAYQ13h9DUKiVb6iPGco069A7ZKtC7nj8QBfxNhrU7OWzXd3PTShzTQV/q5iFWOlHuwIcltObQg7oKyEJUb5cOLT+4rbNSQDdMJYeJS82b69NSx/Q2dW/a3KOsiz9xft7k8ovdPayBXzDf/S0RJIe1/uFvIbNhJVXWK1TscTDsreKrK5EFzTsGAmL2ysSfZEipl98ODfi9pPeHViEJltlcU70+QWRKJO+eimH2aVIEd5bLvLG3EwVIkxdMxnyuWujyIIzUd/FH6WwljjKCn68VifFDgtJVBUMqx3lDTPFRWRzBQjFlecXVgdQM4ONUCTFjR75WgcQrujnKlDT9aRJ/ytOa3Q6K8tcXvW9W7ZVYbx3Z/rwp2bczK3F8iFWs3htb866CAJBkb8vIjg0FiL5Hd71+fqFz9+Rnmnb5nZOBoaN/18fd05yBhPpaOayNRemrV2oPfACiT1ezapbbGIY4DxZ1w3YQu7UFr8caAETQcHCJo/TpcrIczpFcdzicUopISwCSFRQByDD3wHW3v+ZAsPl+ehBWh7OSy/SJh9dw/gRPCITel1Y40CS5Fx0w49WctltO6PX+VVAeMGya6oc+oLTus3WS+wCeVbJh5XzYMAHhR9oEu72rBHrXz8mv7ZhTtZ97lXh33gVEghSe/l+uAbUIZ+vdte2nIIwHaWcaQbD4xyYTDHe7Q4FoIgPmuKtAILPd5bVGeIOojxr8406DI6sktAgu4c0hqwvKViuxrK3RGnkH0ZoENgJ1E/NhBxx03a17d9/AVNDU3B2j2k0M3fwkdHCgDtlgv2F8fEm/KAun72NKHbb1+5QMAcjswGmWWTZEED0xhfI9dY3BKN21OU9Qg6VLDBzfqI7A2ZbPM6oIDdhEMy6kQONSe+V2DinGaoaTlerShzJOdD+vIpaV4dFYGXUcQvRWpLTEIhuVSWgBxoDOT/YerauIfEpgL6MCUtHAjODYNwsgjSdco0mThfD10CFkHUwBQBERKyKicD9ZAkn1jM3cuklgTGPXfNkhw5NJqgczV/QkSkDYwNMeVdGeFCDUGBW92A1AyFAsi0ZRSV/rX+NXILLSJdCIZ5xuRxoXTFMthdnrC8IPbuWLsUC7difNZtbSg5pKfQzpXCLA8eScB1ExuCBib18DIqsH/NIf5ITTQuppKZ9t5FuPnBwbF1ISYg7J3uRLrApjfa3y+Se/bHJOGQ8DwvkueeoZSepV/aLn/cpcqf1+d9Ahjy//FL/sZQmseZWCx6cOCCkEbNOcRzib8BhAYLOcCFUctmaohRReZ6YHCRBQb098FUCMaox3AokUUXZ/27OpQtdwEhmqc/SAaW8v1gIiZLXfpXjGGCggzUhFI49hpYLvD1RqnfFWLXjk9su9LAPtHne9UGv+0mH4cV81+0M3FIAKi6q9vWZPULNafOqoq6A611UwAVdnzp6/WSFB2Fzcrc5zAUxc7nH7FFT1afMg58V57DFAFQNOHI55SHOYcFDve6yf4+U0Cuqrtzv7g0maMWD7eZU7gKD7v3k17xUDelqfJaeTjDfJOBW3kWb4euovEJBeVfA6eylp9aCMZA3XiqE3NnErZMVqyb00gWsiwpnw+w1Syxt39MEJvb0jMkdNqJyn0d7Q9Z3hR8CmnIY0kOMRmWfI0vspkCmj30sQ3EYLfoTOpCaNszE02T7yLJTWsh7STdqCRsvpUeQ1jPkeXvqIgNLiud5faQE05D70Q+ETaifXLrHbiGcEEABsta31seHkPQUFrMjxS7L4sbmKLVA0mLvS7mokzryLl3aizpb6fFVo01N+Ynn2fB2sGUNCnaF62cZZKCY99rnd6AF61YStGDzpExg2KXN42UhO7JhixnYPGCobTXNuKgfkczHY8r88D7v4CowEBAV90+Z5AakiGLju5wHUJi/ewbZC5HUu1+ZRUpIEIXWP0j6eQqGWWz1+21Ho3KJILTkexgIhsgzZOBvgTgsDvleugPDU9H6dTkIA3lC001QmAGg+qoRaxgK9rGFRp6dPUTPCF0F93nsFHEnFlOYTp0V8X5G42JF2WhofCy3ULK5VZf+DWHRgeZc4QK46qj3GGOQafeMTiOVLHhncro2ueFdDiE0SYodjlBLyeLfOSplCZVdlHGImPbQzANpuJNV9BRUWzOk+Pt5SAUmA4bVmHTzsBzqHGvChCUnTfZ+jLPSkMtARLa1ksg/dfONp4LkJ4lGIpkDmx0/4XloCYAXoHuFgGSGWcsb0bVMkm4WOIWiC2nqfAcIbQV4PuT09AGk+Q+7e1xhsO6lw4hQTfaOkZnMTnDWon84scBFY8zgXbKrsCwMasQ7EuORqm2GDTPLaoLw54jP1tryJOkJv12NCt+8AyP28eiyAFeAZOvTz0Qg/bLy/q8vcDDKWnc23WcT6hp/uJ0Xn6bCJ7YQ2/12p1YQBMh4OCUTLDrWYCKk1Vk4B7c1r215uAOj1kD1Q0bhs8e0A1W0W1u2hGMzDBsEXi+HzKvnx5Oc7EzIVo3rHVxYcQF3cLPeeywbi0LgQigA57UvA8LYvecTB46Ep4KbXCb8ByhsC2o6JjLYm+O7KuLKpyMGSLeIlMSgopPdCPY8hUpUPp50SF8+CR00fTwyCqFZntr2kNcgKeqTxZRcLYaeuRFKXtAeSAsDvxWAOjotJ0bah+qwJAzd06LNkISrZ0a3jrFggt2gJ3csBxXzgrhnfADpvReIP6hM5tCGquGffjLdtPdi9l/yIdwWgMoBJcTQLum7oSQ0aV3tGJQPAcbl3yDP0aTdKK0jD+0lc7+4sS1SDW2j1+liroraDYd0Q23qI9ZUtdKOO/RlWROVQ2i4WY3csXaJkSkmOO1QhYw3mdngwgTdUcz/SiwEqYFJhVyNyKL2uxmZ3snWap6bBNJgYfQWNNb4xdFtfA5iGfKJkXn0lRc1I8E41D2/xaWw3o1CDxjmuXvS2AliwT6yCjHA7hmyACnJMqlq74tlN2CMILVmV8DtkZwZh8TwH52ME8JG7JB05xgAMrwRKN9OU3i8bpWgaUbtKdV2HCilYat7y3VSqiCqv5kzWOR4AgDrOiMnYsYNJt77z7nyT+taqm38PiMYP7q8IiE33nEpiZCceQFH98DBvg3yyo+Pnkk3bca0fK5bjNIGbDG3OcP5SiUDEYxXGky6x0dnHwO9EavGUBwUhQa05b6ndQlJCz/3rYxitjD1vG4DGrpgqCe+xwhzSqqjaICZFtNUG6XeUNPUgIPpw0+4Vo05fNlPmI0NTMRxGzGa57nkDgcn6dgfHjqCIslghf45SJQriLe/v7thTD4gaNIjL81QppuENCE5Fl3MQ08mhQFSzjfu5Fwz5kt/o9N0spxCWAO763vO7LVhh8bFanxzFuldnSXbEfpxqIIo66KQXp4WKONe93gCITbMsT9J4HH/eh+xl9zzt8xx8edMm3bd4TKq8CLtvh3qqTmTlw0ZCfhJKSnBCR4BBlKHw4maZBX2sSe5WDxI6T25g0Q55HgDe8iFx9lFCrzZ/oaLyW/fgCJRRSDGa5Xb6AKnzHduvM5C7Gk+kcIl3F2DZmjwNNqPU9DPjzU4vEOiJqzXdAVmnu3gFBKL7UMdnT5cCJAedz7nvHMufu1dkQukIstgDR0CsSRMR9hMEKpJ5y86MINI/5IlLT/CL833T7d4TJpWswRLF/5odkeGd8yvigVezf1BA/Mpi4ej00zLz7rmQ9SXsHGHoqEuCIZWzStZJfhIELUD9mYFMXH0LFgOgyKp0L5EbAPZ28ptX3ewtxcTP7CwFlNW/eDstqD2hh5WDt0YaGDS0+NVPTKuxyF/WskXobS20xc9iFTvQNSdgtFYOiwIQ41lSf5Aa44y6dt4Y0kz/gWH/PlsYyN3OX0tFRlGm2gjo95rEzt+4Eeq91B6z3FPw9GXo2v7es+L38schPAAzsLEzJ9/pqiLoWhOn/BHXhMHOGM3tPLFcVfP5koI43JhqEDvM3MEjVb8cEIgaabyL46LfLQqcOXZQ/ihHqYhZcN1EAzFC5KYDCoAv9dGTCkobIwkCQtRH4qUOJL5G2n3vVE0VF8OMJXPGwSH9qV/RtY0BYZ/S7HYUy5l2ZAG2MNRHV0PjA7ZzgyWtb1jGcTaxpt1k2W6cCsjUjyQo2se0t4jUvCNeGQSI+LCOVZFA5ai3Wx61kr4ny05WYYH3olg5sBW1bf6iiX5Pn9v5vaYcfxDjZjP3m09fgibIxT9dIOIulQkaauP1OZMVnp0UOtuaesiwe56f/zLtRiEZlhHi29q8JgqyZNGPt8KAYX6UKhC8Rjg0lc9wdYgSnlU/ThYQcrI+ys0opPg3H4g6uOjQkiqp7tDSnPfiulvpGXNaYoEW4hnxuRKLL1KB2L9Eqs6n4U3SdCyrghChn0Pge3lilC1iJnbR+xxPU7ZAZrb+fViXhSz1VAqfPo6I/hgIooBN5dhsm9Fk4a0glg5SxOVVRbbfprh57bcYGkUV5JSV1T68Y+gsdjbnhJ6S6+sBrIuA/mrJO33osrZ0exNSN27zqj0ognXlfE+HtzeIPFSjX6skmNmUe1Pm3zMv9NrU6GIsGBuo3ToS3V4HEadO8dlGP92+22w4FKfQ/dD6HhKkXFgsmwWHy0ZUK8Evtm5kZENtZSOUTe8ABXb5fkewraGyk3Q8VjczVy7vyvlF70Nivmcv/1bZwtJFtuCrOB2rPa5WjsKn+FhIqkRRKQSvjjAwfAm39CRuby4BgbDNiSPHKWffqa8qEN6sW/w2o3lFPIAK6Sh/bulVa/8sDs+9CQmy6WsK5TYUKaLOI10dztuaSQgyjxSjPiQugNJhFty6ihjqtIzvlcwV1Ewedd0iiBTUYf02biizT/RvmXge1gG0bmVe7arR2+wGd8XHlQcMp7E0iXHMzbPygiduk8HsbVWOj665BzEqgMsPRbpPSj+iwBSBuD/riXwKvyim4L7KtZtCR7Yv0pne5bOnFPQ19Wyx54No1aDHmQWiCrJbdRklihRHj26z73mSkjavkmSXGNRkKlzsNTkFktXW97MFVoD6Snlr8IrSoi3BtoeLKyqL39JNV1UEu494sK0Ox1CjIE3LpSfw9IcppL0pp3uAhyKYL+tobzPJH9F4j60t5yrkqM5Dmf2ZoqCgJJZAufa2orGgt4db/OnweZZ8s5S/R6rlrzi6a/iDVS+8yVnfhorUqzVIbW8DPxmhZXlMgI4C2lM99yi+C0B/qx36fbD8IvrtTAz5gMX/Z6wZtS6pvdq8WsACKnExpp5Lz6XqmOanQSimX0+lba+LOkNerDD96BaKKn5IJqjN9yKQ7NqN/raKNiCmvdnZq1C72HlgYLO1gIUc7qX64hbuogiOJJBMR31ujr0ArIhzp9yPcTWYcQTEqZhiP1sTUjzxEfMeDn4ucEWFdcPMhoJe1GPSEuLd3eHqz5rIe+Q302aoVPZczAp63+FDswYi308wY/DIUipbhM7T1KOQZgplea0UiIs5pJI+MXGNuHIRYwZdfTRRn5UVVX6/yYCpb2H8w3qpEF1ZkpZrdpi9dgkQVU5ZXiKhQgZtR9kO5fY4fyljtRMpbRZX2m00Su5+SBqorBt0hO96VN80k7jU4enle86XkFny5CQvivXKntgCFBuNU4N9xQnGASggSVrjwbzO1gj35I4mcBgra8x3T558pLAyx9O5YPJpQFAYQq5NWLVFJFSy49wSJ0xJMTNL8IjZUzqqs6Jw1nmLCSarM5Vqar98aaZU4uoO2VNYFAOz/LYJK4CdmFmq8ntSGDDtceDFcxT9WY9dX1HAWILlnGnUWZd5K3uoVDgfugnasB20zVbpcQlLWkus6X1OctagWOtUb4sp2cNJ+ehjMH2tgOOzIgechrRWttrpZVmRKW9PGsr4FJc2tHaxQ8Oz6ZjWkvxgg/29r/fREGJQFZvsAJ5EIZgIA5AWSvUQTo3H54VDNxkW1z1OVqmP2Ps1AtbFOqeRcC7/2UAKq/a43cVAJJ3oRws5f1y4Qi1+ylyS3xYwGcy7DiEIjuZs7EmlcOF2PFUCqbszR7lGiGLAQBGo+NkJR/yJ0bvXfPxcBBBxyuyn2UARcAkGXw4GZLj2yWS7iuxk6TNm4fhRBmDi4vU7ZF1A8IzE250PF5KTqJESnTw/xVRddezA6XNQWPtVxKJiZjlSJ9gWCA78kou/53G/1VOe4wpQepO71xQ6pcI7jGa0ns8UHPSXLPwca6XygxsPnw2ISLTaQxCVlk6rpqH71amU+FWdimbT27epQKgBMYNNC0kafyoQaU8TMdSsNcjv5NVKB4aZpHNKEalmTpQCQLBg38/aH/wvqL4kPxwiJSbU50nbfRCgS13hwS6qO548ghnvqXuHNA7YzN2bAYvBmzzLPHEwao0jtGsY7O90bHPmgrHcg/sDWbp4RqI/e5C0k/BRFFJX1u1lW30O0eAKQLaG23voBTUQ21fhLd5DEhQTsAuqG+wlIxQkzu0tycmOaKR31J62DdC49FQ6PyIEpuG4Eor1uXV+n3vOZn0e0+2V9JqQaDIEg7NfLGyIZZ9CRKpzZkP4KvUw6cPPXVNylFC+8weXKm/hUXb+uUaFHE9LerEI/dEk+/Ml70IBk52slq2ZZnra5X0M5kaofcv1cJApAjYPygno6WtKXE+HliuZSb1cK5ic1vJA50gyBrq4bTc67yorQEvV01fiBgS/PUCbH/25lL3a2tZAqc4P2UXTwl7vbZtFGZ4ALKR6v1mJO+n9NceTndgp7WSGKzEZFcSQsma5OaRirvmD3FQUOEnto76KUhFdnx1Sv3/1YXcjd1FF4j1Ox5Uh9FllT8OY9zsDlSjWCj8uIqur4o75EzPE9IzKqj9fIK4/wVeEuOnP2Wg23qzAcrxpAOXlrCxWGRAb5kqCYe6fqxLg90ZQwddYY9Igj9sTCABhm8DIMxFxu2wBqUIN3uZxgHC8P03U2Bz+7cmAbs4W+G7hiehvSfibp6prz5/zYI8Wd/ARkqKgrqtqfh9225ySnuDDL0hd9+8D0rSGC+q5+CvLVfjq+PhxT0DaKz76E+frWe88Y6cDR39YwkH8qiCQkHq6BxK+HAg6iw49P3bfQ4MBigMWeY6sPx/B+YqpqNvBpT3OX9hUTDtrYBp616Sv43f4QB5a8CCvP9q7DUN+TS5KWFtwkjwnCqKHqX+/jRU/8ZRWS8vLHprXO3/15x51r6wyIXENXt4kAIWkxcP98wVCvmgybsJ9MyP8CfoTpd6kolZp7CNfHwuY2qzpsQviSu+bYmDd7YrK9y8sYgqJS6XQ41woZq3Fu4nHypq3eSaDu1FacYxu+5GOWrYTY80vu6StIOSDbz8eOk+A1R72o1ibCLLlqKc+6d3VjZU4PpVjPVrJ/f0BCZ2K5pcAdzMHEFih2GvqXgNaHCh4P7KikD4NZFpn4H0StYf0VeZ3AvKayO53gkoJWzLUpOkgexnJo0tqt9Yi9lhOUVwz405nPZdJb16VmUn0a4MrNX0Up1Nyjl8MonTfAPJ/WLAuGw=="

# ------------------------------------------------------------------ model and helpers
def load_model(name):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    return tok, AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(dev).eval(), dev

def load_questions():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0)
    return [(r["question"], r["answer"].split("####")[-1]) for r in ds]

if SMOKE:
    from smoke_helpers import load_model, load_questions  # noqa: F811

tok, model, DEV = load_model(CFG["MODEL"])
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
EOS = model.generation_config.eos_token_id
EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS]) | {tok.eos_token_id}
log("device " + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"))

def prompt_ids(q):
    msgs = [{"role": "user", "content": q.strip() + "\n\nSolve this step by step in a few short lines. "
             "End with a final line of the form 'Answer: <number>'."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False).input_ids

with torch.no_grad():
    _l = model(torch.tensor([prompt_ids("What is 2 + 3?")], device=DEV)).logits
if not torch.isfinite(_l).all():
    log("fp16 gave non finite logits, switching to float32"); model = model.float()

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
def norm(s):
    if s is None: return None
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try: v = float(s)
    except ValueError: return None
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.4f}"
def extract(text):
    m = re.search(r"Answer\s*[:：]\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m: return norm(m.group(1))
    nums = NUM.findall(text)
    return norm(nums[-1]) if nums else None
def kind(s):
    s = str(s).strip()
    if s == "": return 3
    if re.fullmatch(r"[\d.,]+", s): return 0
    if re.fullmatch(r"[+\-*/×÷=x]+", s): return 1
    if re.fullmatch(r"[^\w\s]+", s): return 2
    return 4

@torch.no_grad()
def generate(prefixes, sample=True):
    outs = [None] * len(prefixes)
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    for b in range(0, len(order), CFG["BATCH"]):
        idx = order[b:b + CFG["BATCH"]]
        L = max(len(prefixes[i]) for i in idx)
        ids = torch.full((len(idx), L), PAD, dtype=torch.long); mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            p = prefixes[i]; ids[r, L - len(p):] = torch.tensor(p); mask[r, L - len(p):] = 1
        kw = dict(do_sample=True, temperature=CFG["TEMP"], top_p=1.0, top_k=0) if sample else \
             dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        g = model.generate(input_ids=ids.to(DEV), attention_mask=mask.to(DEV), max_new_tokens=CFG["MAX_NEW"],
                           pad_token_id=PAD, eos_token_id=list(EOS), **kw)
        for r, i in enumerate(idx):
            new = g[r, L:].tolist(); cut = next((k for k, x in enumerate(new) if x in EOS), len(new))
            outs[i] = new[:cut]
    return outs

LIDX = list(CFG["LAYERS"])
@torch.no_grad()
def read_path(pids, path):
    """Logits and the chosen layers' states at every position of the answer path."""
    P, L = len(pids), len(path)
    out = model(torch.tensor([pids + path], device=DEV), output_hidden_states=True)
    logits = out.logits[0, P - 1:P - 1 + L].float()
    hs = torch.stack([out.hidden_states[l][0, P - 1:P + L] for l in LIDX], 0).float().cpu().numpy().astype(np.float16)
    return logits, hs        # hs[:, j] is the state before path token j, hs[:, j + 1] the state after it

@torch.no_grad()
def last_states(seqs):
    """States of the chosen layers at the last position of each sequence, batched with left padding."""
    out = np.zeros((len(seqs), len(LIDX), model.config.hidden_size), dtype=np.float16)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for b in range(0, len(order), CFG["FBATCH"]):
        idx = order[b:b + CFG["FBATCH"]]; L = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), L), PAD, dtype=torch.long); mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            s = seqs[i]; ids[r, L - len(s):] = torch.tensor(s); mask[r, L - len(s):] = 1
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        # the inner transformer only, so no scores over the whole vocabulary are computed (that ran out of GPU memory)
        o = model.model(input_ids=ids.to(DEV), attention_mask=mask.to(DEV), position_ids=pos.to(DEV), output_hidden_states=True)
        h = torch.stack([o.hidden_states[l][:, -1] for l in LIDX], 1).float().cpu().numpy()
        for r, i in enumerate(idx): out[i] = h[r]
    return out

def odds_feats(probs_t, t, L):
    p = probs_t
    top2 = p.topk(2)
    p1, p2 = float(top2.values[0]), float(top2.values[1])
    ent = float(-(p * torch.log(p.clamp_min(1e-12))).sum())
    return [p1, p2, ent, np.log(p1), np.log(max(p2, 1e-9)), p1 - p2, t / max(L, 1)]
def type_feats(top, alt):
    v = np.zeros(10); v[kind(tok.decode([top]))] = 1; v[5 + kind(tok.decode([alt]))] = 1; return list(v)

# ------------------------------------------------------------------ stage 1, screening
questions = load_questions()
FIXED_SMOKE = SMOKE and os.environ.get("FORK_SMOKE_FIXED")
if SMOKE and not FIXED_SMOKE:
    test_df = None
    test_q = list(range(len(questions) - 6, len(questions)))
elif FIXED_SMOKE:
    test_df = pd.read_csv("test_points_prev.csv").rename(columns={"q": "qi"})
    test_q = sorted(test_df.qi.unique().tolist())
else:
    test_df = pd.read_csv(io.BytesIO(zlib.decompress(base64.b64decode(TEST_B64))))
    test_q = sorted(test_df.qi.unique().tolist())
pool = [i for i in range(len(questions)) if i not in set(test_q)]
scr = []
pos = 0
while pos < min(CFG["SCREEN_MAX"], len(pool)) and hours() < CFG["SCREEN_BUDGET_H"]:
    chunk = pool[pos:pos + CFG["SCREEN_CHUNK"]]; pos += len(chunk)
    pids = [prompt_ids(questions[q][0]) for q in chunk]
    t0 = time.time()
    outs = generate([p for p in pids for _ in range(CFG["SAMPLES"])], sample=True)
    log(f"screened {pos}, {sum(map(len, outs))/(time.time()-t0):.0f} new tokens per second")
    for k, (q, p) in enumerate(zip(chunk, pids)):
        samp = outs[k * CFG["SAMPLES"]:(k + 1) * CFG["SAMPLES"]]
        gold = norm(questions[q][1])
        right = [int(extract(tok.decode(o, skip_special_tokens=True)) == gold) for o in samp]
        scr.append(dict(q=q, gold=gold, pids=p, samples=samp, right=right, acc=float(np.mean(right))))
mixed = [s for s in scr if CFG["ACC_LO"] <= s["acc"] <= CFG["ACC_HI"]]
lab_qs = mixed[:CFG["N_LAB_Q"]]
log(f"screened {len(scr)} questions, mean accuracy {np.mean([s['acc'] for s in scr]):.2f}, "
    f"{len(mixed)} mixed outcome, {len(lab_qs)} used for labels")
FOLD = {s["q"]: i % 5 for i, s in enumerate(mixed)}      # folds by question for everything mixed

# ------------------------------------------------------------------ stage 2, dense rows and free rows
dense_X, dense_y, dense_fold = [], [], []
free_rows, free_before, free_after_path, other_seqs = [], [], [], []
for s in scr:
    is_mixed = s["q"] in FOLD
    for a, (samp, right) in enumerate(zip(s["samples"], s["right"])):
        if len(samp) < 3: continue
        logits, hs = read_path(s["pids"], samp)
        for j in RNG.choice(len(samp), min(CFG["DENSE_PER_ANSWER"], len(samp)), replace=False):
            dense_X.append(hs[:, j + 1]); dense_y.append(right); dense_fold.append(FOLD.get(s["q"], -1))
        if not is_mixed: continue
        p1t = logits.softmax(-1); pT = (logits / CFG["TEMP"]).softmax(-1)
        topT = pT.topk(2, dim=-1)
        cand = []
        for t in range(len(samp)):
            pt1, pt2 = float(topT.values[t, 0]), float(topT.values[t, 1])
            i1, i2 = int(topT.indices[t, 0]), int(topT.indices[t, 1])
            if pt2 < CFG["MIN_ALT_P"] or samp[t] not in (i1, i2): continue
            cand.append((t, i1, i2, pt1, pt2))
        if len(cand) > CFG["FREE_PER_ANSWER"]:
            cand = [cand[i] for i in sorted(RNG.choice(len(cand), CFG["FREE_PER_ANSWER"], replace=False))]
        for t, i1, i2, pt1, pt2 in cand:
            D = int(samp[t] == i2)
            free_rows.append(dict(q=s["q"], a=a, t=t, top=i1, alt=i2, D=D, e=pt2 / (pt1 + pt2), Y=right,
                                  feats=odds_feats(p1t[t], t, len(samp)) + type_feats(i1, i2)))
            free_before.append(hs[:, t]); free_after_path.append(hs[:, t + 1])
            other_seqs.append(s["pids"] + samp[:t] + [i1 if D else i2])
log(f"{len(dense_y)} dense rows, {len(free_rows)} free rows from mixed outcome questions")
free_after_other = last_states(other_seqs) if other_seqs else np.zeros((0, len(LIDX), 1))
free = pd.DataFrame(free_rows)
free_before = np.asarray(free_before); free_after_path = np.asarray(free_after_path)
if len(free):
    D = free.D.values[:, None, None]
    free_after_top = np.where(D == 1, free_after_other, free_after_path)
    free_after_alt = np.where(D == 1, free_after_path, free_after_other)
dense_X = np.asarray(dense_X); dense_y = np.asarray(dense_y); dense_fold = np.asarray(dense_fold)
log("free row states done")

# ------------------------------------------------------------------ stage 3, labelled points and test points
def greedy_points(qlist, max_pos, fixed=None):
    """Greedy answer per question, its hesitation points and their states. fixed gives (gi, t, top, alt) rows to keep."""
    paths = generate([prompt_ids(questions[q][0]) for q in qlist], sample=False)
    rows, before, after_top, alt_seqs = [], [], [], []
    for gi, (q, path) in enumerate(zip(qlist, paths)):
        if len(path) < 3: continue
        pids = prompt_ids(questions[q][0])
        logits, hs = read_path(pids, path); probs = logits.softmax(-1)
        if fixed is not None:
            want = fixed[fixed.qi == q]
            pts = [(int(r.t), int(r.top), int(r.alt), r) for r in want.itertuples()
                   if r.t < len(path) and path[int(r.t)] == int(r.top)]
        else:
            pts = []
            for t in range(len(path)):
                pr = probs[t].clone(); top = path[t]; pr[top] = 0
                alt = int(pr.argmax())
                if float(pr[alt]) >= CFG["MIN_ALT_P"]: pts.append((t, top, alt, None))
            if len(pts) > max_pos: pts = [pts[i] for i in sorted(RNG.choice(len(pts), max_pos, replace=False))]
        for t, top, alt, r in pts:
            d = dict(gi=gi, q=q, t=t, top=top, alt=alt, path=path, pids=pids,
                     feats=odds_feats(probs[t], t, len(path)) + type_feats(top, alt))
            if r is not None: d.update(theta=r.theta, tvd=r.tvd, fork_right=r.fork_right, fork_answer=r.fork_answer)
            rows.append(d); before.append(hs[:, t]); after_top.append(hs[:, t + 1]); alt_seqs.append(pids + path[:t] + [alt])
    return rows, np.asarray(before), np.asarray(after_top), last_states(alt_seqs) if alt_seqs else None

def replay(rows, R):
    """Force each word R times at every point and record right or wrong and the final answer."""
    res = []
    by_q = {}
    for i, r in enumerate(rows): by_q.setdefault(r["q"], []).append(i)
    for n, (q, ids) in enumerate(by_q.items()):
        if hours() > CFG["BUDGET_H"] - 0.7:
            log("time budget reached, stopping replays"); break
        jobs, meta = [], []
        for i in ids:
            r = rows[i]
            for arm, w in (("top", r["top"]), ("alt", r["alt"])):
                for s in range(R): jobs.append(r["pids"] + r["path"][:r["t"]] + [w]); meta.append((i, arm, s, w))
        outs = generate(jobs, sample=True)
        gold = norm(questions[q][1])
        for (i, arm, s, w), o in zip(meta, outs):
            r = rows[i]; a = extract(tok.decode(r["path"][:r["t"]] + [w] + o, skip_special_tokens=True))
            res.append(dict(i=i, arm=arm, s=s, answer=a, right=int(a == gold)))
        if n % 10 == 0: log(f"replays done for {n + 1}/{len(by_q)} questions")
    return pd.DataFrame(res)

lab_rows, lab_before, lab_after_top, lab_after_alt = greedy_points([s["q"] for s in lab_qs], CFG["MAX_POS"])
log(f"{len(lab_rows)} labelled points over {len(lab_qs)} questions, running {len(lab_rows) * 2 * CFG['R']} replays")
rep = replay(lab_rows, CFG["R"])
rep.to_csv(f"{OUT}/replays.csv", index=False)
lab = pd.DataFrame([{k: v for k, v in r.items() if k not in ("path", "pids", "feats")} for r in lab_rows])
lab["i"] = np.arange(len(lab))
g = rep.groupby(["i", "arm"]).right.mean().unstack()
h = CFG["R"] // 2
g1 = rep[rep.s < h].groupby(["i", "arm"]).right.mean().unstack(); g2 = rep[rep.s >= h].groupby(["i", "arm"]).right.mean().unstack()
lab["theta"] = g["alt"] - g["top"]
lab["size"] = (g1["alt"] - g1["top"]) * (g2["alt"] - g2["top"])
def tvd_of(df):
    out = {}
    for i, d in df.groupby("i"):
        pa = d[d.arm == "alt"].answer.fillna("none").value_counts(normalize=True)
        pt = d[d.arm == "top"].answer.fillna("none").value_counts(normalize=True)
        out[i] = 0.5 * sum(abs(pa.get(x, 0) - pt.get(x, 0)) for x in set(pa.index) | set(pt.index))
    return pd.Series(out)
lab["tvd"] = tvd_of(rep)
keep = lab.theta.notna().values
lab, lab_before, lab_after_top, lab_after_alt = lab[keep].reset_index(drop=True), lab_before[keep], lab_after_top[keep], lab_after_alt[keep]
lab_feats = np.asarray([r["feats"] for r, k in zip(lab_rows, keep) if k])
lab["fold"] = lab.q.map(FOLD)
lab["fork_right"] = (lab.theta.abs() >= CFG["FORK_THETA"]).astype(int)
lab["fork_answer"] = (lab.tvd >= CFG["FORK_TVD"]).astype(int)
log(f"{len(lab)} labelled points with replays, fork share {lab.fork_right.mean():.3f}")

if SMOKE and not FIXED_SMOKE:   # make a small labelled test set the same way
    trows, t_before, t_after_top, t_after_alt = greedy_points(test_q, CFG["MAX_POS"])
    trep = replay(trows, CFG["R"]); tg = trep.groupby(["i", "arm"]).right.mean().unstack()
    test = pd.DataFrame([{k: v for k, v in r.items() if k not in ("path", "pids", "feats")} for r in trows])
    test["theta"] = tg["alt"] - tg["top"]; test["tvd"] = tvd_of(trep)
    test["fork_right"] = (test.theta.abs() >= CFG["FORK_THETA"]).astype(int)
    test["fork_answer"] = (test.tvd >= CFG["FORK_TVD"]).astype(int)
    test_feats = np.asarray([r["feats"] for r in trows])
else:
    trows, t_before, t_after_top, t_after_alt = greedy_points(test_q, 10**9, fixed=test_df)
    test = pd.DataFrame([{k: v for k, v in r.items() if k not in ("path", "pids", "feats")} for r in trows])
    test_feats = np.asarray([r["feats"] for r in trows])
    log(f"final test: {len(test)} of {len(test_df)} points matched last run's greedy answers")
test.to_csv(f"{OUT}/test_points.csv", index=False)

# ------------------------------------------------------------------ stage 4, models
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float); ok = ~np.isnan(s); y, s = y[ok], s[ok]
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
def within_auc(df, y, s):
    v = [auc(d[y], d[s]) for _, d in df.groupby("gi")]; v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float("nan")
def spear(a, b):
    r = spearmanr(a, b, nan_policy="omit").correlation; return float(r) if r == r else float("nan")

report = dict(config=CFG, pass_rule=PASS, n_screened=len(scr), n_mixed=len(mixed), n_labelled=int(len(lab)),
              n_free=int(len(free)), n_dense=int(len(dense_y)), n_test=int(len(test)), layers={})
NF = len(free)
for li, layer in enumerate(LIDX):
    k = min(CFG["PCA"], max(2, len(dense_y) - 1))
    pca_s = make_pipeline(StandardScaler(), PCA(k, random_state=0)).fit(dense_X[:, li].astype(np.float32))
    diff_src = (free_after_alt[:, li] - free_after_top[:, li]).astype(np.float32) if NF > k else \
               (lab_after_alt[:, li] - lab_after_top[:, li]).astype(np.float32)
    pca_d = make_pipeline(StandardScaler(), PCA(min(k, len(diff_src) - 1), random_state=0)).fit(diff_src)
    S = lambda x: pca_s.transform(x[:, li].astype(np.float32))
    Dd = lambda a, b: pca_d.transform((a[:, li] - b[:, li]).astype(np.float32))

    # success models, cross fitted by question fold
    Sd = S(dense_X)
    per_arm = {arm: rep[rep.arm == arm].groupby("i").right.apply(list) for arm in ("top", "alt")}
    def fit_mu(exclude_fold):
        md = dense_fold != exclude_fold
        Xs, ys = [Sd[md]], [dense_y[md]]
        m = (lab.fold != exclude_fold).values
        for arm, A in (("top", lab_after_top), ("alt", lab_after_alt)):
            if not m.any(): continue
            for row, i in zip(S(A[m]), lab.i.values[m]):
                outs = per_arm[arm].get(i, [])
                if outs: Xs.append(np.repeat(row[None], len(outs), 0)); ys.append(np.asarray(outs))
        X = np.vstack(Xs); y = np.concatenate(ys)
        return LogisticRegression(C=0.1, max_iter=2000).fit(X, y) if 0 < y.mean() < 1 else None
    mu_lab_top = np.zeros(len(lab)); mu_lab_alt = np.zeros(len(lab)); mu_free_top = np.zeros(NF); mu_free_alt = np.zeros(NF)
    for f in range(5):
        mdl = fit_mu(f)
        if mdl is None: continue
        ml = (lab.fold == f).values
        if ml.any():
            mu_lab_top[ml] = mdl.predict_proba(S(lab_after_top[ml]))[:, 1]; mu_lab_alt[ml] = mdl.predict_proba(S(lab_after_alt[ml]))[:, 1]
        if NF:
            mf = (free.q.map(FOLD) == f).values
            if mf.any():
                mu_free_top[mf] = mdl.predict_proba(S(free_after_top[mf]))[:, 1]; mu_free_alt[mf] = mdl.predict_proba(S(free_after_alt[mf]))[:, 1]
    mdl_all = fit_mu(-99)
    mu_t_top = mdl_all.predict_proba(S(t_after_top))[:, 1] if mdl_all else np.zeros(len(test))
    mu_t_alt = mdl_all.predict_proba(S(t_after_alt))[:, 1] if mdl_all else np.zeros(len(test))

    # doubly robust effect estimate for each free row
    if NF:
        e = free.e.clip(0.02, 0.98).values; Df = free.D.values; Yf = free.Y.values
        phi = mu_free_alt - mu_free_top + Df * (Yf - mu_free_alt) / e - (1 - Df) * (Yf - mu_free_top) / (1 - e)
        phi = np.clip(phi, -3, 3)

    # feature blocks
    F1 = lambda feats: np.asarray(feats)
    F2 = lambda feats, bef: np.c_[feats, S(bef)]
    F3 = lambda feats, bef, at, aa: np.c_[feats, S(bef), Dd(aa, at)]
    Xl = {1: F1(lab_feats), 2: F2(lab_feats, lab_before), 3: F3(lab_feats, lab_before, lab_after_top, lab_after_alt)}
    Xt = {1: F1(test_feats), 2: F2(test_feats, t_before), 3: F3(test_feats, t_before, t_after_top, t_after_alt)}
    Xf3 = F3(np.asarray([r for r in free.feats]), free_before, free_after_top, free_after_alt) if NF else None
    ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12)))
    size = lab["size"].values; theta = lab.theta.values

    # cross validated check on the labelled questions, used to pick the layer
    cv = np.full(len(lab), np.nan)
    for f in range(5):
        tr, te = (lab.fold != f).values, (lab.fold == f).values
        if tr.sum() > 10 and te.any(): cv[te] = ridge().fit(Xl[3][tr], size[tr]).predict(Xl[3][te])
    scores = {}
    for v in (1, 2, 3): scores[f"V{v}"] = ridge().fit(Xl[v], size).predict(Xt[v])
    scores["V4"] = np.abs(mu_t_alt - mu_t_top)
    m5 = ridge().fit(Xl[3], theta); scores["V5"] = np.abs(m5.predict(Xt[3]))
    if NF:
        m6 = ridge().fit(np.r_[Xl[3], Xf3], np.r_[theta, phi]); scores["V6"] = np.abs(m6.predict(Xt[3]))
    res = dict(cv_spearman_size=spear(cv, size), cv_auc_noisy_fork=auc(lab.fork_right, cv),
               free_average_effect_dr=float(np.mean(phi)) if NF else float("nan"))
    for name, sc in scores.items():
        test[f"{name}_L{layer}"] = sc
        res[name] = dict(auc_fork_right=auc(test.fork_right, sc), auc_fork_answer=auc(test.fork_answer, sc),
                         within_q_auc=within_auc(test, "fork_right", f"{name}_L{layer}"),
                         spearman_abs_theta=spear(sc, test.theta.abs()))
    report["layers"][str(layer)] = res
    log(f"layer {layer}: cv spearman {res['cv_spearman_size']:.3f}, test AUC V1 {res['V1']['auc_fork_right']:.3f} "
        f"V3 {res['V3']['auc_fork_right']:.3f} V4 {res['V4']['auc_fork_right']:.3f} "
        f"V5 {res['V5']['auc_fork_right']:.3f} V6 {res.get('V6', {}).get('auc_fork_right', float('nan')):.3f}")

best = max(report["layers"], key=lambda k: (report["layers"][k]["cv_spearman_size"]
                                             if report["layers"][k]["cv_spearman_size"] == report["layers"][k]["cv_spearman_size"] else -9))
B = report["layers"][best]
report["best_layer_by_cv"] = int(best)
report["test_entropy_auc"] = auc(test.fork_right, [f[2] for f in test_feats])
v3, v1 = B["V3"]["auc_fork_right"], B["V1"]["auc_fork_right"]
verdict = {
    "PASS v2 detector reaches the target on unseen questions": bool(v3 >= PASS["min_auc"] and v3 - v1 >= PASS["min_gain_over_v1"]),
    "the change after each word adds over the state before": bool(B["V3"]["auc_fork_right"] > B["V2"]["auc_fork_right"]),
    "free rows through DML help": bool(B.get("V6", {}).get("auc_fork_right", 0) > B["V5"]["auc_fork_right"]),
}
report["verdict"] = verdict; report["hours"] = round(hours(), 2)
test.drop(columns=[c for c in test.columns if c in ("path", "pids")], errors="ignore").to_csv(f"{OUT}/test_scores.csv", index=False)
lab.to_csv(f"{OUT}/labelled_points.csv", index=False)
with open(f"{OUT}/report.json", "w") as f: json.dump(report, f, indent=2, default=float)
print(json.dumps(report, indent=2, default=float))
print("\nVERDICT (best layer by cross validation: %s)" % best)
for k, v in verdict.items(): print(f"  {'YES' if v else 'NO '}  {k}")
log("done")
