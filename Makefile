# Offline targets: no model is called. PY can point at a venv python.
PY ?= python3

.PHONY: test reproduce check

test:
	$(PY) -m unittest discover -s tests

# Regenerate every summary, number file and chart from the committed raw
# outputs, in dependency order.
reproduce:
	$(PY) src/verify_data.py
	$(PY) src/analyze_act1.py > /dev/null
	$(PY) src/summarize.py > /dev/null
	$(PY) src/analyze_act2.py > /dev/null
	$(PY) src/analyze_strengthening.py > /dev/null
	$(PY) src/analyze_big_judge.py > /dev/null
	$(PY) src/analyze_big_judge14b.py > /dev/null
	$(PY) src/analyze_harness_offline.py > /dev/null
	$(PY) src/equivalence_tests.py --write > /dev/null
	$(PY) src/reanalysis.py > /dev/null
	$(PY) src/analyze_keigo_followup.py
	$(PY) src/posthoc_keigo_followup.py > /dev/null
	$(PY) src/render_readme.py
	$(PY) src/make_charts.py > /dev/null
	@echo "reproduce: done"

# Fails if regenerating changes any committed text output. PNGs are
# excluded because font rasterisation differs between machines; the
# chart data they are drawn from (eval/charts/chart_data.json) is checked.
check: reproduce
	git diff --exit-code -- README.md eval ':(exclude)eval/charts/*.png'
	@echo "check: committed outputs match the raw data"
