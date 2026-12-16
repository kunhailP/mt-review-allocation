PYTHON ?= python
JOBS ?= 4
ARCHIVE ?= data/mtme.tgz
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
.PHONY: fetch reproduce check figures summarize paper verify
verify:
	$(PYTHON) src/recheck.py --summarize
	$(PYTHON) src/small_queue.py --summarize
	$(PYTHON) src/followup.py --summarize
	$(PYTHON) src/transfer.py --summarize
	$(PYTHON) src/allocation.py --summarize
	$(PYTHON) src/shortlist.py --summarize
	$(MAKE) check figures
fetch:
	mkdir -p data
	curl -fL --retry 3 https://data.statmt.org/wmt26/mt-metrics-eval-v2.tgz -o "$(ARCHIVE)"
reproduce:
	mkdir -p results
	$(PYTHON) src/prepare.py "$(ARCHIVE)"
	$(PYTHON) src/legacy.py
	$(PYTHON) src/audit.py --jobs $(JOBS)
	$(PYTHON) src/betting.py --jobs $(JOBS)
	$(PYTHON) src/diagnose.py --jobs $(JOBS)
	$(MAKE) summarize
	$(PYTHON) src/geometry.py --jobs $(JOBS)
	$(PYTHON) src/stability.py
	$(PYTHON) src/joint.py --jobs $(JOBS)
	$(PYTHON) src/pilot.py --jobs $(JOBS)
	$(PYTHON) src/reflection.py --jobs $(JOBS)
	$(PYTHON) src/report.py
	$(PYTHON) src/recheck.py --jobs $(JOBS)
	$(PYTHON) src/small_queue.py --jobs $(JOBS)
	$(PYTHON) src/followup.py --jobs $(JOBS)
	$(PYTHON) src/transfer.py --jobs $(JOBS)
	$(PYTHON) src/allocation.py --jobs $(JOBS)
	$(PYTHON) src/shortlist.py --jobs $(JOBS)
	$(MAKE) check figures
summarize:
	$(PYTHON) src/summarize.py
check:
	$(PYTHON) -m unittest discover -s tests -v
figures:
	mkdir -p paper
	$(PYTHON) src/plots.py
paper: figures
	bash paper/build.sh
