.PHONY: test demo lint bench
test:
	python3 -m unittest discover -s tests -v
demo:
	python3 demo.py
lint:
	ruff check batchline tests demo.py
bench:
	python3 -c "import time; t=time.perf_counter(); exec(open('demo.py').read().replace('__main__','__bench__')); print(f'demo import+defs: {time.perf_counter()-t:.3f}s')"
