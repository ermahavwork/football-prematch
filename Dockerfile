# Среда проверки: та же, в которой решение собрано и прогнано. Сети у контейнера нет (--network none).
FROM python:3.15.3-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-dev.txt /tmp/
RUN pip install --no-cache-dir -q -r /tmp/requirements-dev.txt
RUN useradd -m -u 1000 runner
USER runner
WORKDIR /w/repo
