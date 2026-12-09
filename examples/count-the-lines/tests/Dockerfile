FROM ubuntu:24.04
RUN mkdir -p /app/work && printf 'alpha beta\ngamma\ndelta epsilon\n' > /app/work/words.txt
WORKDIR /app

COPY --chmod=755 . /tests/
