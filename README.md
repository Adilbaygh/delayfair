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
(тестлар, 300 та дарахт, тармоқ, вақт, тақриз текширувлари, мақола расмлари 1–4; seed 20261208 ва 77).
Қўшимча стресс-тест (run_all'га кирмайди, ~3 дақиқа): `python scripts/stress_set_check.py` —
Algorithm 1 нинг тўплам текшируви 925 мисолда аниқ рационал жавоб билан солиштирилади
(`results/stress_set_check.json`).

Текширилган муҳит (v1.2.7): Python 3.13.5, numpy 2.5.5, scipy 1.18.1 (HiGHS 1.12.0),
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

## Версиялар тарихи (Algorithm 1)

| Версия | Ўзгариш | Регрессия тестлари (`tests/test_review.py`) |
|---|---|---|
| 1.1.0 | λ(1+ε) параметр силжитиш (хато: D̂=(1e-10,1), ĉ=(1e-11,0.9) да 0.9 қайтарарди, λ*=0.1) | — |
| 1.2.0 | силжитиш олиб ташланди; қолдиқ графда манбадан етиб бориш (энг катта минимизатор) | `test_review_counterexamples` |
| 1.2.1 | тўхташ — қондириш улушидаги интервал (абсолют 1e-13 ҳажм чегараси D̂=(1e-14,1) да 0.9 ни қабул қиларди) | `test_absolute_floor_counterexample`, `test_tiny_demand_with_tiny_capacity`, `test_near_tie_below_resolution_gives_eps_bottleneck_set` |
| 1.2.2 | вақтлар аниқ таққосланади (T−τ=2^-31 ойнаси 1e-9 чегарада йўқоларди); қуйи чегара — сиғимларга мослаб масштабланган жадвалдан, толерантликсиз; ҳар икки учга ϱ=1e-13 яхлитлаш захираси | `test_short_positive_window_is_kept`, `test_schedule_lower_bound_has_no_feasibility_tolerance`, `test_interval_ordered_on_random_trees` |
| 1.2.3 | Φ_T(S)/D̂(S) нисбати аниқ рационал арифметикада, жадвал юклари `math.fsum` билан (2000 та 1e-16 терминалли занжирда майда қўшилувчилар йўқолиб, интервал 1 ни қамрамасди) | `test_many_tiny_terminals_on_a_chain` |
| 1.2.4 | чексиз сиғимлар ҳам аниқ нисбатда аниқ белги сифатида (float'га қайтиш йўқ); `scripts/paper_figures.py` репозиторийда ва `run_all.ps1` да | `test_infinite_terminal_capacity_exact_ratio` |
| 1.2.5 | статик тор қирралар E*, κ̄ ва T0 (Лемма 3, Теорема 2(iii)) аниқ рационал арифметикада: нисбий 1e-12 толеранс сиғимлари 1/2 ва 1/2+1e-14 бўлган терминалларни бирлаштириб, κ̄=0.5, T0=0 берарди (аниқ қиймат κ̄=0, T0≈5e13) | `test_near_static_tie_exact_kappa_bar_and_T0` |
| 1.2.6 | Algorithm 1 fallback guard: LP fallback after |J|+2 maximum flows (was |J|+3); larger legend in Fig. 3 | — |
| 1.2.7 | ёпиқ интервал тўпламни тасдиқламайди: қайтарилган S нинг аниқ нисбати алоҳида текширилади (Step 6, `set_verified`); текширув ўтмаса ва L ≤ 1 бўлса, λ_p = min{1, λ(1+ϱ)} да битта қўшимча max-flow; барибир ўтмаса, S «unresolved». v1.2.6 тармоқ сиғими 2d (d=1e-10) бўлган мисолда ёпиқ интервал билан S=J (нисбат 1.1) қайтарарди, аниқ жавоб S*={A,B}, λ̄=1 | `test_closed_interval_does_not_verify_set` |

Интервал сонли: қуйи учи барча сиғимларни қаноатлантирувчи аниқ жадвалдан, юқори учи аниқ тўплам нисбатидан
олинади; яхлитлаш ϱ билан қопланади, қатъий қамров учун йўналтирилган яхлитлаш (interval arithmetic) керак.

## English summary

`delayfair` computes the exact delay-aware satisfaction guarantee λ*(T) in single-source lossy
capacitated canal trees (Theorems 1–2 of the UMJ manuscript), the closed-form bounds, the price of
delay and the max-min fair allocation.

* Everything (tests, 300 random trees, representative network, timing, review checks, CSV results
  and the figures used in the paper): `powershell -ExecutionPolicy Bypass -File .\run_all.ps1`
  (on other systems: `pip install -r requirements-lock.txt`, then `python -m pytest -q tests`,
  `python scripts/verify_random.py 300`, `python scripts/network_study.py`,
  `python scripts/scaling_and_tightness.py`, `python scripts/review_checks.py`).
* Figures 1–4 of the paper: `python scripts/paper_figures.py` (last step of `run_all.ps1`; reads
  `results/*.csv` and `results/review_checks.json`, writes `fig_gap`, `fig_lambda`, `fig_price`,
  `fig_volumes` as .pdf and .eps to `paper/`).
* Algorithm 1 (`dinkelbach_mincut`) returns a numerically checked interval `[lower, upper]` of
  width ≤ 1e-12 in satisfaction units: the lower end from an explicit schedule scaled to satisfy every
  capacity, the upper end from an explicit set ratio evaluated in exact rational arithmetic; both are
  widened by 1e-13. Rigorous containment would need directed-rounding interval arithmetic.
* The field `certified` in the code and in the CSV files (`dink_certified`) means only that this
  floating-point interval closed to the tolerance (width ≤ 1e-12); it is not a rigorous certificate.
  In the paper such intervals are called "closed", otherwise "unresolved".
* A closed interval does not by itself verify the returned bottleneck set (v1.2.7). The field
  `set_verified` (`dink_set_verified` in the CSV files) reports a separate check of the exact
  uncapped ratio, Φ_T(S)/D̂(S) ≤ L + 1e-12·max{1, L}; if it fails (after at most one further
  maximum flow at λ_p = min{1, λ(1+ϱ)}), the scalar interval is kept and the set is unresolved.
  When L > 1, λ̄ > 1 and λ* = 1: no user is a bottleneck, and the set is verified only if the
  uncapped interval is closed as well.
* The representative network in `data/gaj_representative/` is synthetic (design norms), not measured.
