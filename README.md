# TimeLine Research

*Discovering physics beyond the arrow of time.*

TimeLine is a self-checking AI research laboratory that runs on one laptop, around the clock. Its question: **is travel or signalling to the past possible?** Nobody has proved it impossible, and nobody has shown it possible, so the lab builds the case both ways with evidence. We hope it is possible, so it looks hardest for loopholes, and it reports plainly when one fails. It reads the physics literature, writes one research idea every hour, and turns every idea into a calculation that can rule it out. New laws must survive real measurements. Nothing is ever called a discovery.

**Technical report:** [TimeLine: A Self-Checking AI Laboratory for the Physics of Time Travel](paper/TimeLine-Technical-Report.pdf) (second edition, 43 pages: architecture, UML diagrams, algorithms, search and full-text reading, the case file, tests, results and the problems we found).

<p align="center"><img src="showcase/timeline-poster.png" alt="TimeLine Research poster" width="460"></p>

## At a glance

- **Three research tracks**, taken in turn: the past (wormholes, warp bubbles, time loops), the future (rockets, light sails, black-hole orbits), and new physics.
- **Every idea is tested.** Formulas are checked for units in a sandbox. A formula for a quantity the lab already knows (photon energy in a throat, Casimir or throat energy density, clock time, Schwarzschild radius) is also compared with the lab's own: exact laws must match exactly, estimates within a factor of 4. A wrong number in front stops the idea at step 2, because units alone cannot catch it. Each idea runs one calculator, and the calculators are order-of-magnitude estimates from published arguments.
- **New physics against real data.** A proposed change to the clock law is bounded by six clock experiments, from lithium ions at 0.338c to muons at γ = 29.33 and the star S2. A proposed change to the Casimir law is bounded by three force experiments.
- **Check and fix.** Mechanical mistakes (units, symbols, inputs, the wrong check) are caught and sent back to the writer before an idea is saved.
- **Self-check before saving.** The lab runs the draft's own calculation, formula and derivation checks in the sandbox and shows the writer the results; it may revise once, as a physicist corrects a page after working it out. The revision is kept only if it passes the quick checks at least as well as the draft.
- **The case, both ways.** Seven arguments that past travel is impossible are examined one per past-track entry: what each really proves, how firmly, and which assumption an escape would have to break. The Overview shows each verdict and whether the independent checker agreed.
- **An eight-step evidence ladder.** Steps 1 to 5 are automatic, with a teacher model, a prior-work search and an independent judge. Steps 6 to 8 need people and experiments.
- **Safe to leave running.** It works only on AC power, pauses for CPU load, CPU heat and GPU temperature, and runs calculations in an isolated process with network access blocked.

## Quick start

Requirements: Windows 10 or 11, Python 3.14 and the packages in `requirements.txt`. The local Qwen3 4B model needs an NVIDIA GPU with at least 3.5 GB free; without it, the lab still searches, calculates and uses the cloud models.

```
pip install -r requirements.txt
python -B lab.py --data-dir state
```

Then open http://127.0.0.1:8765. To turn on the cloud writer and teacher (gpt-oss-120b on Groq) and the judge (Gemini), put `groq-key.txt` and `gemini-key.txt` in the data folder. Both files are ignored by git. Run the tests with `python -m unittest discover -p "test_*.py"`.

## How it works

Open [the local dashboard](http://127.0.0.1:8765/) to browse the research notebook, search physics papers, and run calculations. On Windows, double-click `start-lab.cmd` to start the lab and open the dashboard. The site listens only on the loopback interface. Searches send physics keywords to Crossref, arXiv and OpenAlex, and the research database stays on the machine.

## Research and controls

Automatic research starts the next eligible scan while the laptop is awake, plugged in, and within its limits. Searches continue during the short break between model reviews. A search that returns no live records backs off for one minute before trying again. Use **Run cycle now** to queue a scan or **Pause** to suspend automatic research. Closing the browser leaves the worker available. A paused state and a thermal hold survive restart. A Windows scheduled task can start the worker after sign-in.

The worker selects a research topic, deduplicates and ranks papers, and pairs a prediction with a bounded case or control. A restricted subprocess runs the SymPy or SciPy calculation. A separate reference calculation or known benchmark checks its output. The archive saves predictions, inputs, source records, and failed or passed results in SQLite and Markdown. A passed check is queued for one skeptical Qwen review. The draft suggests an assumption to challenge and a follow-up test. Approved lessons from Learning can inform future reviews. [arXiv API manual](https://info.arxiv.org/help/api/user-manual.html) · [OpenAlex authentication](https://help.openalex.org/api/authentication/) · [SymPy documentation](https://docs.sympy.org/latest/)

**Tools** runs checks with your own inputs, including while the automatic worker is paused. There are five SymPy checks and two SciPy checks. SciPy finds the speed needed for a target clock lag and integrates one elliptical orbit to estimate a satellite clock’s elapsed-time difference. Manual results go into the notebook without advancing the automatic schedule. [SciPy root finding](https://docs.scipy.org/doc/scipy/reference/optimize.html) · [SciPy orbit integration solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)

The local installation already includes the calculator dependencies. For a portable copy without those files, run `python -m pip install --target lab-deps --only-binary=:all: sympy==1.14.0 mpmath==1.3.0` from the lab directory.

**Sources** opens the searchable archive, with an option to view the latest ranked results. The ranked view gives matching titles one slot. All source records remain available in the archive. In **Sandbox checks**, figures appear inline as you scroll. Matplotlib runs on the CPU with a 15-second timeout and caches the PNG locally. Use **Load earlier checks** to browse older results and their figures. [Matplotlib’s noninteractive backends](https://matplotlib.org/stable/users/explain/figure/backends.html)

## Laptop resource limits

Research searches, calculations, and figures use the CPU. Automatic and on-demand Qwen reviews use the NVIDIA GPU. Start conditions include AC power, CPU load below 45%, GPU temperature below 90 °C, and at least 3.5 GB of available GPU memory. The lab polls GPU temperature during a review and checks again before saving it. A reading of 90 °C or above stops inference and starts a one-hour hold on research and new calculations. When the hour ends, work waits for a fresh reading below 75 °C. Missing readings suspend automatic research and GPU reviews. The dashboard stays available throughout the hold. Each review runs in a separate process with a 128-token limit, a 52-second generation deadline, and a two-minute break afterward. The local llama.cpp Vulkan runner reuses the downloaded `qwen3:4b-instruct` model and releases GPU memory when it exits. [Qwen3 4B Instruct](https://ollama.com/library/qwen3:4b-instruct) · [llama.cpp](https://github.com/ggml-org/llama.cpp)

## Learning from reviews

Choose a saved calculation that passed, then request a Qwen review. It drafts a reusable lesson and compares two excerpts if the check has papers from different years. The review links the sources it used. When a saved calculation has supported inputs, Qwen can select a different, predefined sandbox case. **Run suggested check** executes that case, checks it against its numerical reference, and saves the outcome in **Sandbox checks**. Edit and approve a lesson to include it in future reviews of that tool. Archive it to stop reusing it while preserving the record. [Hermes persistent memory](https://hermes-agent.nousresearch.com/docs/user-guide/features/memory) · [Hermes skills](https://hermes-agent.nousresearch.com/docs/user-guide/features/skills)

**Lesson experiment.** Each review of a tool that has saved lessons randomly includes or leaves out those lessons, 50/50. Every review gets a rule-based score with no extra model call: whether the note cites the check's numbers or papers, whether the lesson is new, whether Qwen picked a runnable follow-up, and whether that follow-up passed. **Review history** compares the average score of the two groups. After about 10 reviews in each group, it shows whether lessons help. Approving a lesson that nearly repeats an active lesson for the same tool is refused.

## Journal and proposal map

The **Journal** tab and `lab-journal.md`, next to `research-memory.md`, are the lab's readable notebook. Whenever something new has happened, an online model writes an entry from the lab's own records (the local Qwen, when it writes, does so at most once an hour). Each entry has what it learned, the open question, its plan, the next search phrase, an optional idea, and how that idea could be ruled out. It also gives a verdict on its previous idea. Ideas are always labelled **unverified**. A journal entry is one Qwen run of up to 320 tokens.

In other free GPU slots, Qwen classifies one new time-travel paper at a time using fixed choices: its approach, what it needs, the main known obstacle, and whether it claims to avoid that obstacle. Papers that claim to avoid an obstacle appear under **Worth reading**. They also add a search phrase. Every other cycle searches a phrase from this pool instead of the topic's fixed query. A phrase that finds no new papers in 10 searches is retired.

**Time-travel calculators.** Four sandbox tools test proposals for reaching the past. Each is an order-of-magnitude estimate from a published argument, checked against a separate closed-form reference:
- **Wormhole vs. the quantum energy limit** (Ford and Roman 1996): can a throat of a given radius stay open? A metre-wide throat fails by about 10¹⁸. The argument averages the negative energy over a sampling time that must be short compared with the throat's light-crossing time b/c, a fraction x of it; the radius limit is 7.9 × 10⁻³⁶ m / x². The lab once took x = 1, the strictest reading (about half a Planck length). It now lets a throat pass if the bound holds for some x of at least 0.01, which gives a limit of 7.9 × 10⁻³² m, about 5,000 Planck lengths; the 0.01 floor is an estimate, stated in every result. This came from a ChatGPT lesson the lab checked (formulas, numbers and all seven references) before using it. Below the Planck length no tested physics applies, so such a throat is labelled "outside known physics" and stays at step 2.
- **Casimir plates for a wormhole:** the plate gap needed to supply a throat's negative energy density. It passes only if the plates are at least an atom apart **and** the quantum energy limit lets the throat stay open. Plates an atom apart need a throat above about 10¹⁵ m, and the limit allows only throats below about 10⁻³¹ m, so no throat passes.
- **Time-loop paradox for one qubit** (Deutsch 1991): whether a consistent classical history or a consistent quantum (Deutsch) history exists.
- **Warp bubble wall and energy** (Pfenning and Ford 1997): the maximum wall thickness and the negative energy a 100 m bubble needs.

Scheduled cycles include these four topics. When a journal entry contains an idea, Qwen picks one calculator and one input that could rule the idea out. The lab runs it straight away, attaches the result to the entry and shows it to the next entry. A calculation can rule an idea out, but it cannot confirm one.

**Teacher corrections and reviews.** When the teacher disagrees with Qwen's classification of a paper, the map uses the teacher's answer and marks it "corrected by the teacher", keeping Qwen's original for comparison. Automatic Qwen reviews only cover calculations whose tool and inputs have not been reviewed before, so more GPU time goes to the map and the journal.

**The idea ladder.** Every journal idea is placed on a plain-language ladder of 8 steps:
1. Idea written down
2. Makes sense (units and numbers)
3. Survives known limits (a lab calculation did not rule it out). The time-loop paradox check (`ctc_qubit`) does not count on its own. It assumes the loop already exists, and Deutsch's rule always finds a consistent state, so it cannot rule anything out. A past idea also needs a check of how the loop is made.
4. A bigger AI found no mistake (the teacher says the idea holds)
5. Might be new (the teacher does not recognise it)
6. Makes a testable prediction
7. An expert agrees
8. Confirmed by experiment

The lab checks steps 1 to 5 automatically. Steps 6 to 8 need people and laboratories, and only step 8 is a discovery. The **Overview** shows the best idea so far and why it stopped. When an idea reaches step 5, the lab notes it once and saves a plain-English summary for a physicist in `worth-showing/` in the data folder. The summary states that it is not a discovery.

**Two research tracks.** The past track asks whether a signal or traveller can reach its own past. The future track starts from what is proven: moving fast or sitting deep in gravity slows a clock. It then asks how to actually send a person years into the future. Four engineering calculators serve the future track, each checked against a separate closed-form reference:
- **Energy for a trip to the future:** kinetic energy (γ−1)mc² against about one year of world energy use.
- **Fuel for a relativistic rocket:** Ackeret's relativistic rocket equation for a four-burn round trip.
- **Laser light sail:** acceleration 2P/(mc), and whether a person could survive it.
- **Time near a black hole:** circular-orbit time dilation and tidal stretch.

Their verdicts are "within reach" or "beyond today", using stated lines: 1% of a year of world energy, a round-trip mass ratio of 1,000, and 10 g. Scheduled cycles include four future topics and seven future search phrases. The idea scout alternates tracks. The journal covers both. Evidence reports state which question an idea answers.

**Evidence reports.** A full write-up of an idea in APA 7 student-paper format. Each report has a title page, abstract, introduction, method, results, discussion, limitations, conclusion, references and an appendix of the lab's raw records. It is saved as a Word document (`reports/` in the data folder; it also opens in Google Docs) and a web page linked from **Journal → Evidence reports**. The Groq model (gpt-oss-120b) writes it, with Gemini as backup. References cannot be made up: the writer only sees a numbered list of sources and may cite them only as [n]. Every source is first confirmed against Crossref (DOIs) or arXiv. The APA reference list is built from those official records, and any citation number outside the list is removed and counted in the report's note. Ideas that reach step 4 get a report automatically. Any idea on the ladder can get one with **Write an evidence report**. A report states the idea's ladder step and is never called a proof unless step 8 (an experiment) is reached.

**The Knowledge page** shows a live map of how the lab's parts connect, with current numbers, and a live grid of every approach against every obstacle.

**The Gemini judge (optional).** Save a Gemini API key in `gemini-key.txt` in the data folder and restart the lab. Ideas that reach step 3 of the ladder then get an independent second opinion from Gemini (`gemini-3.5-flash-lite` by default; change it in `gemini-model.txt`). Gemini uses Google Search to look for earlier work. Step 4 then needs both the teacher and Gemini to find no mistake. Step 5 needs every reviewer, including the paper search, to call the idea possibly new. Only step-3 ideas are sent to Google, at most one every 10 minutes, so it uses a handful of requests a week. The web sources Gemini found appear under the idea's ladder.

**The idea scout.** About every 6 hours, the larger cloud model (through the same Groq keys) proposes one bold but testable idea. It reads the proposal map, ruled-out ideas and surviving formulas, and gives a formula and, only when one fits, a lab calculator. The lab then searches the saved papers and arXiv for related work, and a second request judges whether the idea is already known. The idea goes through the same formula check and calculator as a journal idea, then a separate teacher review, and lands on the ladder. The scout never grades its own idea. The teacher checks scout ideas before anything else. Scout ideas appear on the **Journal** page with the closest papers found.

**Automatic learning (like Hermes).** Lessons no longer wait for you. A review's lesson is approved automatically when it is grounded in the check, new, and scores at least half the quality points. Each calculation keeps at most 3 active lessons, and the oldest is retired. A separate lab memory of up to 2,200 characters (the size of Hermes's MEMORY.md) collects two things on its own: ideas a calculation or formula check ruled out ("dead ends") and the teacher's advice on journal entries. Near-duplicates are skipped, and the least-used entries are retired to stay within the budget. Every journal entry reads this memory. If the lesson experiment shows lessons lower review scores (10+ reviews per group, 0.1 lower), automatic approval pauses by itself. On the **Learning** page you can turn automatic learning off, which is like Hermes's approval setting, and **Forget** any memory.

**Who writes the journal.** With a Groq key, gpt-oss-120b writes the entries one after another, starting the next as soon as a new check or paper is in; Groq's rate limits set the pace. If a request fails, OpenRouter's free model (at the same pace, up to its daily allowance) or else Qwen (at most once an hour) writes entries for 30 minutes before Groq is tried again. The teacher check of a Groq-written entry is the same model checking itself, so treat it as weaker; the Gemini judge is the independent check for ideas that reach step 3.

**Staying on and staying healthy.** While research can run (plugged in, not paused, not cooling down), the worker asks Windows not to sleep. The screen can still turn off. When the lab pauses, cools down or runs on battery, it lets the laptop sleep normally. Closing the lid may still put the laptop to sleep, depending on your Windows lid setting. If a GPU job (journal or map) fails twice in a row, it is skipped for 30 minutes so the other jobs keep running. The **Overview** shows a health box with plain warnings, for example no activity for 15 minutes, no journal entry for 3 hours, papers waiting with no map progress for 2 hours, repeated GPU failures, or a resting teacher.

**Teacher check (optional, uses the internet).** To turn it on, save one or more Groq API keys in `groq-key.txt` in the data directory, one per line, then restart the lab. Every 15 minutes a larger Groq model (`openai/gpt-oss-120b` by default) checks one recent proposal-map entry or journal entry. To change the model, put a model ID in `groq-model.txt`. Each check sends that paper's public abstract, or that journal entry and its activity summary, to Groq. If a key hits its rate limit or is rejected, the next key is used. When every key is resting, checks wait until the earliest one is usable again. The teacher's corrected classifications become worked examples in Qwen's map prompt. Its advice on a journal entry goes into the next one. Every check is appended to `teacher-examples.jsonl` as future fine-tuning data. The **Journal** tab shows how often the teacher agrees with Qwen. The teacher can be wrong too, so treat a disagreement as worth a look, not as proof.

**OpenRouter (optional).** Save a free OpenRouter key as `openrouter-key.txt` in the data folder and restart. Paper classification, automatic calculation reviews and the backup journal then go to a free model first (`nvidia/nemotron-3.5-super-vl:free`; `openrouter-model.txt` changes it). The lab counts its requests (about 48 a day, six kept back for the journal) and pauses after a refusal; whenever OpenRouter is unavailable or used up, the local Qwen does the job as before. Only public paper text and the lab's own research data are sent, and free model hosts may log them. The search embedder and reranker stay local.

**OpenAlex** limits anonymous use to a shared daily budget. When the budget runs out, the lab stops calling OpenAlex until shortly after midnight UTC. To get a separate budget, create a free key at openalex.org and save it as `openalex-key.txt` in the data directory, then restart the lab.

**Semantic Scholar** is the fourth source. Without a key it shares a public pool that is often full; a refusal leaves it empty for that cycle and pauses it for 15 minutes. A free key from semanticscholar.org saved as `semantic-scholar-key.txt` gives the lab its own allowance. Only papers with a DOI or an arXiv number are kept from it.

**Filling in abstracts.** About 60% of saved records came without an abstract, so only their title could be searched. Each search cycle the lab asks OpenAlex, in one request, for the abstracts of up to 50 of them. Each paper is asked about once; if OpenAlex is paused or unreachable, the papers wait for a later cycle.

**How the library is searched.** `papers.rank_papers` scores title and abstract with BM25F: each field is length-normalised against its own average, so a short title-only record no longer outranks the same topic with an abstract, and title words count 2.5 times. Words are lightly stemmed (converting, converted → convert) and accents are ignored (Gödel = Godel). A glossary of standard terms (CTC, QEI, ANEC, FTL, Morris–Thorne, Alcubierre, Gott, Novikov and others) adds the other forms of a term to the query at half weight. When several records are versions of one paper, they take one slot and the version with an abstract is shown.

**Retrieval test** (`retrieval_bench.py`). 40 search phrases, written the way the journal and scout write them, each with the paper that answers it, plus 20 held-out phrases (`retrieval_holdout.py`) written afterwards from a random sample of the library and never used to tune anything. Any version of a target paper counts as a hit. Run `python retrieval_bench.py --data-dir <data folder> --show`. On the lab's library of 11,200 records:

| | Top 10 | Top 50 | Mean reciprocal rank |
|---|---|---|---|
| 40 tuning phrases: before → after | 77.5% → 85% | 90% → 95% | 0.605 → 0.672 |
| 20 held-out phrases: before → after | 90% → 100% | 95% → 100% | 0.693 → 0.745 |

**Search by meaning** (`embeddings.py`). A local embedding model, nomic-embed-text v1.5 (146 MB, Q8_0, SHA-256 checked against Hugging Face), runs in llama.cpp's `llama-server` on the laptop's GPU, so no paper text leaves the computer. It turns each paper's title and abstract into a 768-number vector, stored in `vectors.sqlite3` in the data folder; embedding the whole library took under a minute. A search phrase is embedded the same way, and the closest papers are fused with the keyword ranking by reciprocal rank (each list's rank r adds 1/(60 + r)). New or changed papers are embedded at the start of each cycle, up to 300 at a time. If the model is missing or its server stops, search falls back to keywords alone. The lab starts the server itself; it is off in the tests.

| Same tests, all 11,200 records | Top 10 | Top 50 | Mean reciprocal rank |
|---|---|---|---|
| Tuning: keywords → keywords + meaning | 85% → 87.5% | 95% → 97.5% | 0.672 → 0.680 |
| Held-out: keywords → keywords + meaning | 100% → 95% | 100% → 100% | 0.745 → 0.781 |

The gain is real but small; with 60 phrases, most of these differences are one or two phrases. Meaning alone was tried too and was best on the held-out set (MRR 0.806) but worst on the tuning set (0.592), so both are used together. A right paper is now in the top 50 for 97.5–100% of phrases, so what remains is the order within those 50.

**Reading the papers, not just their abstracts** (`corpus.py`). An abstract says what a paper claims; the derivation, assumptions and limits are inside. The lab keeps the full text of its key papers: for 20 core questions (quantum inequalities and wormholes, chronology protection, Deutsch and postselected CTCs, no-signalling, Casimir measurements, Gott strings, the Kerr interior, warp drives, time-dilation tests and others) it takes the best matches, finds each paper's arXiv version (directly, or through OpenAlex for journal DOIs), and reads it from ar5iv, arXiv's HTML rendering, which keeps every equation's LaTeX. At most one request goes to arXiv every 3 seconds, as arXiv asks; a paper that fails to load is tried again after 6 hours. Each paper is split into passages of about 200 words, labelled with their section, and embedded. Full texts stay in `passages.sqlite3` in the data folder and are never published. The search cycle reads two more key papers each time, and the key papers are rechosen daily.

**Only established, relevant passages.** Giving the writer passages can make it worse, and the lab measured that before turning it on. On 24 benchmark questions (deriving, judging claims, weighing evidence), the writer answered 24/24 on its own and only 21/24 when given the four best-matching passages: it backed away from settled physics after reading speculative papers (for example, it stopped calling entanglement-based signalling refuted after reading a paper on signalling to the past with postselected loops). Keeping only papers cited at least 10 times (citation counts and journals from OpenAlex) still gave 20/24, now because of off-topic passages: the rest-energy question was given warp-drive passages. So two filters are applied: passages come only from papers cited at least 10 times (34 of the 62 read), and each must score at least −2 on the reranker for that question (an on-topic passage scored −0.75 where unrelated ones scored −5 and −11). Under the gate, the four questions that went wrong got no passages at all, and the nine that did get passages had all been answered correctly with them. This removes the harm measured; it does not show a gain, because these questions are textbook level and the writer already gets them all right. The weekly hidden-answer test therefore asks every question that passes the gate a third time, with its passages, and records with versus without, so the lab keeps measuring whether reading the literature helps.

**The writer reasons from passages and cites them.** Each hourly journal entry is given up to five passages that pass both filters and best bear on its question (found by meaning, ordered by the reranker, at most two per paper), numbered [P1] to [P5], each labelled with its journal and citation count. It is told that a passage reports what its authors claim, not settled fact, and that one paper does not overturn established results such as no-signalling, quantum energy inequalities or measured time dilation. Often no passage passes; then the entry is written as before. It is told to base what it learned and its idea on them, to cite each one it uses inline as [P1], to cite only for what a passage actually says, and to say plainly when a claim is its own reasoning. The quick checks send back a draft that cites a passage it was not given, or whose "learned" cites none. The independent checker model then reads every cited passage and reports whether the citations are supported, partly supported or not supported; a citation that does not support its claim counts as a physics error. The journal page lists the passages each entry read, and the Learning page shows the citation verdict with each check.

**Reranking.** A reranker, bge-reranker-v2-m3 (636 MB, Q8_0, SHA-256 checked), runs in a second local `llama-server`. Unlike the embedding model, it reads the search phrase and each paper together and scores how well the paper answers it, so it only reorders the best 50 candidates. Its order is blended with the fused order by reciprocal rank; it adds about 2.7 s per search. The journal's search cycle and the idea scout both use it. If it is missing or stops, search goes on without it.

| Same tests | Top 10 | Top 50 | Mean reciprocal rank |
|---|---|---|---|
| Tuning: fused → reranker order alone → blend | 87.5% → 85% → **87.5%** | 97.5% | 0.680 → 0.696 → **0.725** |
| Held-out: fused → reranker order alone → blend | 95% → 100% → **100%** | 100% | 0.781 → 0.722 → **0.820** |

The blend is better than either order alone on both sets. From the original keyword search to now: top 10 went from 77.5% to 87.5% (tuning) and 90% to 100% (held-out); mean reciprocal rank from 0.605 to 0.725 and 0.693 to 0.820. What no search over titles and abstracts fixes is a phrase that names only the authors of a result the paper itself does not name: "Hawking time machines forbidden by vacuum polarization" still ranks 23rd and "Ford Roman quantum inequality wormhole" 25th.

**CPU heat.** Windows reports a CPU *performance limit*, normally 100%. When it stays below 85% for three readings in a row, the CPU is being slowed for heat. Research and reviews then pause for 15 minutes and resume once the limit is back above 95%. This hold survives a restart and works alongside the GPU temperature hold.

**Calculation reuse.** When a scheduled cycle repeats the exact inputs of a check that passed in the last seven days, it reuses the saved result instead of starting the sandbox. The reference check still runs. Editing `experiments.py` invalidates every reused result. The paper search still runs on every cycle.

By default the SQLite database is stored in the adjacent `state` directory. To choose another location, run `python -B lab.py --data-dir PATH`. Launch the worker with the same location each time to keep its papers, test outcomes, and schedule.

The notebook exports the most recent 40 checks to Markdown. It includes source links, related research, numerical outcomes, and symbolic checks when available. The export regenerates from the same SQLite history the worker uses.

## Three tracks and the new-physics check

The journal and the idea scout take three tracks in turn: **past** (can anything reach the past?), **future** (how to build a trip years ahead) and **new physics** (a change to a known law that real measurements have not ruled out: the clock law for the future, or the Casimir negative-energy law for the past). The journal switches track with each entry, and the scout switches with each idea.

**Revise and repeat.** Each journal entry judges the last idea on its own track, not the entry just before it. It sees that idea's formula and the lab's check result. If the check failed for a fixable reason, such as units, a symbol name, an input size or a term that breaks, the entry revises it: the idea and formula this hour are the corrected version. If the check showed the mechanism cannot work, the entry drops it and proposes a new one. The dashboard and the notebook show which entry judged which idea.

A new-physics idea must be the known clock law `tau = t*sqrt(1 - 2*G*M/(r*c**2) - v**2/c**2)` plus one new term with a pure-number strength `k`. The `new_physics` check, in `experiments.py`, runs in the sandbox:

1. **Units.** The formula must give a time, and `k` must be a pure number.
2. **Known physics at k = 0.** It must reduce exactly to the known law: speed and gravity, speed only, or gravity only.
3. **Real measurements.** It finds the largest `|k|` that every applicable measurement allows, at 2 sigma and to first order in `k`. The precision figures come from each paper's own abstract:
   - Botermann et al. (2014), lithium ions at 0.338c, 2.3 ppb
   - Bailey et al. (1977), muons at γ = 29.33 (0.99942c) in the CERN Muon Storage Ring. The time-dilation factor was confirmed to 2 × 10⁻³ at 95% confidence, entered as 1 × 10⁻³ at 1 sigma. The numbers come from the abstract on NASA ADS, bibcode 1977Natur.268..301B.
   - Pound & Snider (1965), a 22.6 m tower, 0.76%
   - Vessot et al. (1980), a rocket maser to 10,000 km, 7 × 10⁻⁵
   - Delva et al. (2018), Galileo satellites, 2.48 × 10⁻⁵
   - GRAVITY Collaboration (2018), the star S2 at Sgr A*, ±0.09 statistical and ±0.15 systematic
4. **Does it still matter?** With `k` at that limit, it checks whether clocks change by at least 1% for a ship at 0.99c, or in an orbit at 3 horizon radii of a 4-million-solar-mass black hole.

**Verdicts:**
- **ruled out**: it fails a check, or it is too weak to matter.
- **not testable**: no measurement in the table can see the term.
- **passes**: it survives every measurement in the table and makes a testable prediction.

A pass is never a discovery. The muons at 0.99942c are faster than the 0.99c ship target, so a speed-only term strong enough to matter at 0.99c is ruled out. A caution is shown only when a target is faster than every measured clock. The gap that remains is strong gravity: no clock has been measured near a black hole's horizon, so a term that grows only there can still pass. Passing ideas still go through the teacher, the prior-work search and the Gemini judge on the idea ladder.

### New physics aimed at the past

New-physics turns alternate between the clock law above (future) and the negative-energy law (past). A wormhole to the past needs negative energy, and the only measured source is the Casimir effect between plates. A past-direction idea must be `rho = -pi**2*hbar*c/(720*a**4)` (energy density between plates `a` metres apart) plus one new term with a pure-number strength `k`, using only `a hbar c G k`. The `new_physics_past` check runs in the sandbox:

1. **Units.** The formula must give an energy density.
2. **Known physics at k = 0.** It must reduce exactly to the Casimir law.
3. **Real measurements.** It finds the largest `|k|` the Casimir measurements allow, to first order in `k`, at twice each stated figure. Sphere-plate experiments test the energy per plate area; the parallel-plate one tests the pressure. The figures come from each abstract:
   - Lamoreaux (1997), torsion pendulum, 0.6 to 6 µm (from the title), agreement at 5%
   - Mohideen & Roy (1998), sphere and plate, 1% at the smallest gap, 0.1 µm
   - Bressi et al. (2002), parallel plates, 0.5 to 3 µm, force coefficient at 15%
4. **Can it open a wormhole?** With `k` at that limit, it scans plate gaps from one atom (0.1 nm) to 1 µm. It finds the smallest zero-tidal throat that the most negative energy density could hold open, and the idea passes only if that throat is 1 m across or less. Known physics gives about 10¹⁵ m.

A pass carries two cautions. The closest gap measured in the table is 0.1 µm, so ideas that only grow at smaller gaps are untested there. The check also tests only the energy supply: shaping that energy into a throat, quantum energy inequalities and stability are separate unsolved problems. Decca et al. (2007) is not included, because its abstract gives no precision figure.

## The question: proving it either way

`case.py` holds the case for and against travel or signalling to the past, with sources.

| Argument that it is impossible | How firm | What an escape would have to break |
|---|---|---|
| No-signalling theorem (Ghirardi, Rimini and Weber 1980) | Theorem within standard quantum mechanics | Linear quantum mechanics, the Born rule, no postselection on the future |
| Quantum energy inequalities (Ford and Roman 1996) | Theorem for free fields; for wormholes, an order-of-magnitude bound | Free fields, short sampling times, minimal coupling |
| Averaged null energy condition (Faulkner et al. 2016; Graham and Olum 2007) | Proved in flat spacetime; partly in curved | Flat spacetime, or its achronal form in curved spacetime |
| Chronology protection (Hawking 1992; Kim and Thorne 1991) | Classical part a theorem; quantum part a conjecture | Semiclassical gravity holding up to the moment a loop forms |
| Kay–Radzikowski–Wald theorem (1997) | Theorem for quantum fields on curved spacetime | A fixed classical spacetime: silent on quantum gravity |
| No buildable Gott time machine (Carroll, Farhi and Guth 1992; Deser, Jackiw and 't Hooft 1992) | Theorem in 2+1-dimensional gravity | Point strings in 2+1 dimensions; an open universe of ordinary matter |
| Kerr interior unreachable (Poisson and Israel 1990; Dafermos and Luk 2017) | Strong evidence in classical general relativity | Classical gravity with realistic perturbations at the inner horizon |

**A loophole has to face the measurements.** When an entry says an argument has a loophole, it must test the broken assumption where experiments constrain it, and give the size of the departure its loophole needs:

| Argument | Loophole test | Measurements (figures from each abstract) |
|---|---|---|
| No-signalling | `nonlinear_qm`: a Weinberg-type nonlinearity, in Hz | Majumder et al. 1990 (²⁰¹Hg): below 3.8 µHz; Walsworth et al. 1990 (H masers): 8.9 µHz; Bollinger et al. 1989 (⁹Be⁺): 4×10⁻²⁷ and Chupp and Hoare 1990 (²¹Ne): 1.6×10⁻²⁶ of the binding energy per nucleon. Polchinski (1991) showed such a nonlinearity lets entanglement signal. |
| No-signalling | `born_rule`: third-order interference κ | Kauten et al. 2017 (five-path interferometer): more than four orders of magnitude below pairwise interference; Sinha et al. 2010 (three slits): below 10⁻² |
| Quantum energy inequalities | `new_physics_past` | the three Casimir measurements |
| Gott strings | `gott_strings` | the Planck limit on string tension |

Above the bound the loophole is **closed by measurement**. Below it, it is **open only below a measured bound**: the check reports what that costs, for example at least 4.2×10⁴ s of coherent evolution to build up one radian of nonlinear phase, and the idea stays at step 2, because staying allowed is not the same as sending a bit back. Chronology protection, the Kay–Radzikowski–Wald theorem and the Kerr interior rest on quantum gravity or on regions no observation reaches, and the averaged null energy condition is an integral along an entire infinite light ray, which no finite experiment measures; a loophole in any of these is shown as **untestable today**. The Overview's case table shows each status.

On the other side: Einstein's equations have exact solutions with time loops (Gödel 1949; Morris, Thorne and Yurtsever 1988), and Deutsch (1991) showed quantum mechanics can stay consistent on a loop. One observation is listed: a search for traces of time travellers on the internet found none (Nemiroff and Wilson 2014), weak evidence that says little about physics.

Each past-track journal entry examines one argument in turn. It must state what the argument proves and under which assumptions, name the assumption an escape would need to break, say whether known physics breaks it, aim its idea at that assumption where it can, and give a verdict: **holds**, **has a loophole** (naming it), or **unclear**. The quick checks send back an entry without a verdict; the independent checker treats an unjustified verdict either way as a physics error. The overall answer is never set by a model: it stays *not proven either way* unless an argument is shown to hold with every assumption closed (impossible), or a route survives every argument and an experiment (possible). Most arguments rest on assumptions about quantum gravity, which no one can test yet, which is why the honest answer today is open.

## Primary direction: one bit to the past

The past track asks a narrow question: can a single bit be received before it was sent, even by a tiny fraction of a second? It gets every other journal entry (rotation past, future, past, new physics), and the scout follows the same rotation. The writer may draw on quantum information, retrocausality, closed timelike curves, wormholes, negative energy, spacetime topology, quantum gravity and chronology protection, and may challenge accepted assumptions. Every idea must still name a check that could rule it out.

Three calculators test the ways a bit could travel backwards:

| Check | What it computes | Result so far |
|---|---|---|
| `no_signal_qubit` | Bob's statistics on half of a Bell pair for two measurement choices by Alice (Ghirardi, Rimini and Weber 1980) | Identical for every choice: entanglement alone carries no bit, forwards or backwards |
| `wormhole_bit` | Whether a throat can stay open under Ford and Roman's bound and still pass one bit-carrying photon without that photon collapsing into a black hole | With short sampling the throat stays open below 7.9 × 10⁻³² m and the photon fits above 4.05 × 10⁻³⁵ m, so throats in between pass this order-of-magnitude argument. They still need a negative-energy source (Casimir plates cannot supply it) and a time offset between the mouths. Sampling for the whole light-crossing time would close the window. |
| `pctc_bit` | Lloyd's postselected time loop (Lloyd et al. 2011): the bit's fidelity in the model and the share of runs a laboratory simulation keeps | The model passes the bit, but a simulation keeps runs chosen after both times have passed, so it is labelled **simulated only** |

Three more calculators cover the time loops that general relativity allows without a hand-built wormhole, and the moment a wormhole would become a time machine. These are the routes physicists actually argue about:

| Check | What it computes | Result |
|---|---|---|
| `gott_strings` | The speed two cosmic strings need to make a time loop, γ sin(4πGμ/c²) > 1 (Gott 1991) | At the heaviest tension the microwave background allows (Gμ/c² < 1.1 × 10⁻⁷, Charnock et al. 2016 from Planck 2015 data; Planck 2013 gave 1.5 × 10⁻⁷) they need γ ≈ 7 × 10⁵. Gravitational-wave limits are tighter but depend on the assumed loop distribution, which is still debated. Such a pair has a total momentum faster than light, so it can't be built from ordinary matter (Carroll, Farhi and Guth 1992; Deser, Jackiw and 't Hooft 1992): **ruled out** |
| `kerr_ctc` | Where time loops sit inside a spinning black hole of spin a* (equatorial plane) | Only at negative radius, behind the inner horizon. Mass inflation (Poisson and Israel 1990) and the breakdown of determinism there (Dafermos and Luk 2017) put them **outside known physics** |
| `time_machine_horizon` | How long one wormhole mouth must travel at a given speed before the time offset reaches the light-crossing time of the gap (Morris, Thorne and Yurtsever 1988) | The machine forms, but the calculated vacuum energy grows without limit just before it does (Kim and Thorne 1991; Hawking 1992). Whether quantum gravity stops it is unknown: **outside known physics** |

The Tipler cylinder has no calculator. Hawking's 1992 theorem already says a finite one would need negative energy, and the infinite one is not a physical object.

**A simulation is never backward transfer.** `pctc_bit` and the older `ctc_qubit` are models of a time loop that already exists. An idea tested only with them stops at step 2 of the ladder, and the check-and-fix step tells the writer to choose a check of a physical channel instead. The judge is told each idea's track and what success means on it, so a future-travel idea is no longer marked down for not reaching the past.

**The two directions share findings.** Each journal entry receives the latest checked ideas from the other tracks (`findings_from_other_tracks`). For example, the time dilation of a moving wormhole mouth, which a future-track calculation measures, is what a wormhole time machine would need for its time offset (Morris, Thorne and Yurtsever 1988).

**Learning without learning mistakes.** Dead ends come from calculations, and rules from mistakes the checks caught; both are kept. The teacher's advice is a model's opinion, so it reaches the writer labelled as unverified advice. Progress is measured by what survives the ladder, not by how long the lab has run. It may run for months with every idea ruled out, and that record is still useful.

## Scientific reliability

These safeguards protect the lab from its own mistakes. None of them changes the mission, the eight-step ladder, the hardware guards or the steps that need people.

- **Independent teacher.** The writer and the teacher come from different model families, so they don't share blind spots. gpt-oss-120b (OpenAI) writes journal entries and scout ideas, and Qwen3.8 27B (Alibaba) checks them. gpt-oss in turn checks the local Qwen's paper classifications and backup entries. Set `groq-teacher-model.txt` in the data folder to choose another checker.
- **Knowledge provenance.** Each memory says how it is known. Rules come from mistakes the checks caught. Dead ends record the check that ruled the idea out, its ID and a fingerprint of that check's code. Teacher advice reaches the writer labelled as unverified advice. At startup the lab retires every dead end whose check has changed since it was written, so a bug fixed in a calculator can't keep steering research. Nothing a model says is ever promoted to a rule or a verified result automatically.
- **Ideas must show a derivation.** Each idea with a formula gives 2 or 3 steps that lead to it (`idea_derivation`) and one limit it must reduce to (`idea_limit`, such as `v -> 0: tau = t`). The sandbox checks that each step has the right units, that the first step is not already the answer, that the last step equals the formula, and that the limit holds. A missing or failed derivation stops the idea before step 2, and the check-and-fix step sends it back to the writer first. The logic between steps is not checked, so a derivation that passes is only consistent, not proven. Entries written before this change are not marked down.
- **No repeats of dead ends.** Before an idea is saved, it is compared with every earlier journal and scout idea whose calculation failed on physics grounds (ruled out, outside known physics, or beyond today). It counts as a repeat if it uses the same calculation with about the same input (within 10 %, or a factor of 3 for throat size and string tension), the same new-physics formula, or mostly the same words. The writer is told which entry it repeats and why that entry failed, and is asked for a different mechanism. Replayed on the first 33 journal entries, the check catches #29 and #31, which both reran #19's sub-Planck throat. An idea that failed only on a fixable formula is not a dead end.
- **Derivation checker.** `experiments.run_derivation_check` runs in the sandbox. It tests whether a claimed formula equals a reference formula (symbolically, or else numerically at random points to 12 digits), whether it reduces correctly in named limits such as v → 0, M → 0 or r → ∞, and whether its units match. The benchmark grades formulas with it.
- **Prior-work search for journal ideas.** Journal ideas at step 3 or higher are searched against the lab's library and live arXiv, and the independent model judges whether they are already known. Step 5 now requires this search; a model's memory alone is not enough.
- **Hidden-answer benchmark** (`reliability_bench.py`). Once a week the writer answers 55 fresh questions of five kinds (12 derive, 12 compute, 7 detect, 16 judge, 8 evidence): derive a known formula, compute a number with randomly drawn inputs, spot whether an equation was deliberately broken, judge a claim, and recognise when the evidence is not enough. The answer keys live only in that module and never reach a prompt, the journal or the memory. Each question is asked with and without the lab's memory. The dashboard shows both scores over time, so you can see whether learning helps. A large gap between textbook recall and fresh numbers points to memorised answers. If memory makes the answers clearly worse (by more than 10 points), the teacher advice saved since the previous run is retired. With 55 questions, one wrong answer moves a score by about 2 points instead of 6. A run is asked in three parts of up to 20 questions, about a day apart, so it never takes more than a share of the daily Groq token allowance the journal writer also needs; the score is saved when the last part is done. Numerical questions state the constants they need, so the test measures physics, not recall of digits.

**Not added: Lean 4.** Formal proof in Lean would verify the algebra of a derivation but not its physics, its physics library does not yet cover relativity or quantum energy inequalities, and models would have to write the proofs. It may be worth revisiting if the lab ever produces a derivation worth formalising.

## Ablation experiment: which checks help?

`ablation.py` replays the writer on contexts sampled from the lab's own journal history. The baseline, `plain`, is the same model with the same research data but an ordinary prompt: no rules, saved lessons, reviewer feedback or worked example, and no checks. Four pipelines then share one draft written with the lab's prompt: `raw` (no checks), `fix_basic` (check and fix without the check of formulas in the text), `fix_full` (every quick check) and `fix_self` (plus the self-check). Every result is scored by the same automatic checks, and with `--review` the independent checker also judges it. Results, with every prompt and answer, go to `ablation.sqlite3` in the data folder; a run stops and resumes where it left off.

```
python ablation.py --data-dir <data> --contexts 40 --review --gap 20
python ablation.py --data-dir <data> --report
```

Each setup gets a score: the mistakes the checks still find per entry, where an entry with no idea or calculation counts as five, so the writer cannot score well by proposing nothing. The report gives every mean score a 95 % bootstrap interval, and for each pipeline how much lower its score is than the baseline's, paired by context. The dashboard's **Results** page shows the same numbers, together with the harness rounds and the hidden-answer benchmark; it reads the results files without changing them.

The writer is not deterministic, so small samples mislead (in a two-context trial, `fix_full` did worse than `fix_basic`); use 40 or more contexts. The free Groq tier is shared with the lab, so a full run takes hours; pausing the lab during it is faster.

## Harness loop: improving the writer's guidance

`harness_loop.py` adapts the propose–probe–compose step of Harness² (Xu et al., [arXiv:2610.14224](https://arxiv.org/abs/2610.14224)). The only thing it may change is a short block of writer guidance appended to the journal prompt; the checks, calculators and code stay fixed. In one round, the current guidance writes raw drafts on older journal situations; a model of a different family from the writer reads the mistakes the checks found and proposes two revised texts (general habits, and physics); both are probed on the same situations; if either did better, a model composes the final text. That text is then tested against the current guidance on the newest situations, which were never shown to the proposer. It passes only if mistakes fall by more than noise (paired bootstrap, 95 % lower bound above zero), entries without an idea or calculation do not become more common (such an entry scores as five mistakes, so saying nothing never helps), and no kind of mistake rises clearly.

Nothing reaches the lab until you adopt a passed round by hand. The guidance goes to `writer-guidance.txt` in the data folder and takes its room from the rest of the prompt, so the request size does not grow. `--rollback` restores the previous version.

```
python harness_loop.py --data-dir <data> --gap 20            # one round: about 245 Groq calls
python harness_loop.py --data-dir <data> --report
python harness_loop.py --data-dir <data> --adopt 1
python harness_loop.py --data-dir <data> --rollback
```

The situations are fixed per results file, so try it first with `--probe 3 --heldout 3 --repeats 1 --results dry.sqlite3`.

## Check and fix before saving

`precheck.py` runs quick checks on each draft journal idea before it is saved. It looks only for mechanical mistakes:
- an input outside the calculator's range;
- a formula with an unknown symbol or wrong units;
- a new-physics formula that breaks before the measurement test;
- a time-loop check, which cannot test the idea;
- a formula with the wrong number in front, a missing or failed derivation, or a repeat of a dead end;
- text that describes a different case from the one calculated (`consistency.py`). The idea's own numbers are read in the calculator's units (a throat in m, a speed in c, a radius in horizon radii or GM/c², an angle in degrees or π, a laser power in GW, a string tension, a spin) and must agree with idea_value within 5%. For the four future-travel calculators, a time-dilation factor the text claims must agree with what the calculator gives within 15%. Replayed over the 46 saved ideas it caught exactly the four real mismatches: #22 (2π written, 180° tested), #23 (4 GM/c² is 2 horizon radii, 4 tested), #30 (a factor of 7 claimed, 2.29 for the 0.9c trip the calculator tests) and #34 (2.5× claimed, 1.26× calculated), and flagged nothing else.

If it finds any, the writer gets its draft and the mistakes back. It has up to two rounds to fix them, and the version with the fewest mistakes is saved. Physics results, such as a throat that cannot stay open, are not mistakes, and the writer is told not to change an input just to pass a limit. The first draft and its mistakes are kept in the entry's context. The activity feed and the notebook say what was fixed. With gpt-oss each fix takes one more Groq call of about 3 s. With Qwen it takes one more GPU run of about 10 s.

On the new-physics track the lab picks each hour's check. If the writer's formula already gives that check's quantity (`tau` for the clock law, `rho` for the Casimir law) but names another check, the lab sets the check itself. The idea is not changed.

**Open puzzles.** `research.OPEN_PUZZLES` gives the journal and the scout real measurements and questions that known physics has not settled. An idea may try to explain one, but it must still agree with every other measurement. Each puzzle's numbers are quoted from its source's abstract:
- the Hubble tension: Riess et al. 2022 and Planck 2018;
- the neutron lifetime: a beam method (Yue et al. 2013) and a bottle method (Gonzalez et al. 2021). The 4.4-sigma gap is the lab's own arithmetic from those numbers;
- the Earth flyby anomaly: Anderson et al. 2008;
- chronology protection: Hawking 1992.

The Pioneer anomaly is listed as resolved (thermal recoil, Turyshev et al. 2012), so ideas do not build on it.

**More measurements.** Bailey et al. 1977 (muons at γ = 29.33) was added to the clock table from its abstract on NASA ADS. The papers below were not added, because no open abstract gave both the conditions and a precision figure:
- Chou et al. 2010 (optical clocks) gives no precision figure.
- Harris et al. 2000 (Casimir) gives 1% at a gap it does not state.
- Sushkov et al. 2011 gives only a fit quality.

A row can be added once those numbers come from the paper itself.

**Qwen's window.** Qwen writes the journal with a 6,144-token window (12,000-byte prompts), so it sees every rule and memory note. Other Qwen jobs keep 2,048 tokens. A journal run needs about 4.1 GB of free GPU memory and took 27 s of its 52 s limit in a real test.

## Rules and training examples

**Rules.** Memory entries of kind `rule` describe mistakes the journal keeps making, such as wrong symbol names or wormhole sizes already ruled out. They are listed first in every journal prompt and given to the scout. They are never retired automatically. Both writers get prompts of up to 12,000 bytes, so they see all of the memory. When a prompt must be trimmed, rules are kept after other background is cut.

**Training examples.** Nothing is trained yet. After each journal export and each teacher check, `training.py` rebuilds these files in `training/` in the data directory, ready for a later LoRA fine-tune of the local Qwen:
- `qwen-journal.jsonl` holds journal entries that have an idea, that the teacher agreed with, whose idea calculation ran, and whose formula and derivation passed. An idea that a calculation ruled out still counts: that is honest work.
- `qwen-ledger.jsonl` holds paper classifications as the teacher answered them.
- `qwen-journal-kto.jsonl` holds every judged entry labelled good or bad, in the unpaired format KTO fine-tuning reads. Bad means the teacher found errors, the formula had wrong units or the wrong number in front, the derivation failed, or a simulation was the idea's only test.
- `qwen-journal-pairs.jsonl` holds preference pairs for DPO: a draft that check-and-fix caught (a repeat of a dead end, a wrong factor, a missing derivation) as "rejected", and the fixed entry the writer then saved as "chosen".

The hidden-answer benchmark is never used for training, so it stays a fair test of any model that comes out. `summary.json` counts everything and lists why other entries were left out. The Learning page shows the counts and whether there is enough for a first fine-tune (about 300 good journal examples and 100 labelled mistakes).

**Why nothing is trained yet.** Only 2 journal entries have passed every check so far, and a fine-tune on so few would mostly copy them. Training also needs PyTorch and a training library, which are not installed, and about 10 GB of disk for them and the base model. Once there is enough data, the plan is to train a LoRA adapter outside the lab, run the hidden-answer benchmark on the fine-tuned model, and keep it only if it scores better than the current one.

## Evidence required to close the research

The active objective is evidence for a signal reaching its own past. A successful sandbox calculation or a model note leaves that objective open. The previous design describes an independently timed, preregistered test using an unpredictable challenge and a receiver record committed before the challenge is generated. The initial clock tests measure only predictions from relativity.

When a qualified reviewer has accepted two independent experimental reports, place their evidence files in the data directory. Use distinct filenames starting with `evidence-` and compute their SHA-256 digests. Then save `verified-result.json` in the same directory using this shape. The worker checks the file identities and records the reviewer’s decision. Scientific assessment remains the reviewer’s responsibility.

```json
{
  "objective": "past_signal",
  "accepted": true,
  "reviewer": "Name of reviewer",
  "finding": "Conclusion supported by the reviewed measurements",
  "evidence": [
    {"team": "First independent team", "file": "evidence-original.pdf", "sha256": "64-character SHA-256 digest"},
    {"team": "Second independent team", "file": "evidence-replication.pdf", "sha256": "64-character SHA-256 digest"}
  ]
}
```

## License

MIT, see [LICENSE](LICENSE). The optional dashboard fonts are not included and are not covered.
