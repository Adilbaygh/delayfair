# MPC-01 · delayfair

Ҳисоблаш лойиҳаси (1a-мақола): ирригация дарахтида транспорт кечикишлари ҳисобга олинган
кафолатланган қондирилиш даражаси λ*(T), Теорема 1* ва Теорема 2* (такомиллашган шакл).

## Тузилиш

| Йўл | Мазмуни |
|---|---|
| `delayfair/network.py` | Дарахт модели (A1–A6), CSV'дан ўқиш, келтирилган катталиклар ĉ, D̂, τ, π, H |
| `delayfair/theorem1.py` | ламинар ранг f, Φ_T, κ(S), LP (Теорема 1 (i), иссиқ бошланиш билан), тўлиқ кесим, Динкельбах + min-cut, лексимин |
| `delayfair/theorem2.py` | Λ0, Λ_low, Λ_up, ρ, кечикиш нархи, κ̄, T_full оралиғи |
| `delayfair/simulate.py` | физик вақтда мустақил симуляция (1-лемма текшируви) |
| `delayfair/generators.py` | тасодифий дарахтлар, 6.5-мисол, гармоник мисол, синтетик тармоқ |
| `scripts/verify_random.py` | 300 та тасодифий дарахтда барча тасдиқларни текшириш |
| `scripts/network_study.py` | тармоқ бўйича жадваллар ва графиклар (`python scripts/network_study.py data/gaj`) |
| `scripts/scaling_and_tightness.py` | ҳисоблаш вақти ва ρ баҳосининг аниқлиги |
| `tests/` | pytest тестлари (7.3-бўлим + янги тасдиқлар) |
| `results/`, `figures/` | CSV натижалар ва расмлар (`run_all.ps1` яратади, репозиторийга киритилмайди) |

## Ишга тушириш

Ҳаммасини бир буйруқда (.venv яратади, пакетларни ўрнатади, тестлар ва барча ҳисоблашлар):

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

Алоҳида қадамлар:

```powershell
python -m pytest -q tests
python scripts/verify_random.py 300
python scripts/network_study.py
python scripts/scaling_and_tightness.py
```

Ёки ҳаммасини бир буйруқ билан: `powershell -ExecutionPolicy Bypass -File .\run_all.ps1`
(тестлар, 300 та дарахт, тармоқ, вақт, тақриз текширувлари; seed 20261208 ва 77).

Текширилган муҳит (v1.2.0): Python 3.13.5, numpy 2.5.5, scipy 1.18.1 (HiGHS 1.12.0),
networkx 3.7, pandas 3.1.2, matplotlib 3.11.2, pytest 9.2.0; Windows 10 (x64, AMD).
Аниқ версиялар: `requirements-lock.txt` (`pip install -r requirements-lock.txt`).

## Маълумотлар

`data/gaj_representative/` — Gone Abat Jap учун **репрезентатив** тармоқ (36 тугун, 35 қирра,
20 сув олиш; лойиҳа меъёрлари: Маннинг кесими, 1.1 л/с/га, декадага 950 м³/га, йўқотиш
1–2 %/км, манба эҳтиёжнинг 78%). Ўлчанмаган; ҳар бир қаторда `source` устуни асосни кўрсатади.
Ҳақиқий ўлчовлар келганда
`data/gaj/edges.csv` (edge_id, parent_node, child_node, l_m, v_ms, h_m, c_m3s, eta, source)
ва `data/gaj/users.csv` (user_id, node, D_m3) жойланади ва
`python scripts/network_study.py data/gaj` юргизилади.
