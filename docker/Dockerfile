FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates \
        libopenblas-dev liblapack-dev zlib1g-dev libgflags-dev \
    && rm -rf /var/lib/apt/lists/*

COPY ACORN /opt/ACORN
WORKDIR /opt/ACORN

RUN git clone --depth 1 --branch v3.10.4 https://github.com/nlohmann/json.git /opt/json \
    && cmake -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF \
          -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CXX_FLAGS="-mavx2 -mfma -mf16c -mpopcnt" \
          -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/opt/json \
          -S /opt/ACORN -B /opt/acorn-build \
    && make -C /opt/acorn-build -j"$(nproc)" faiss

COPY src /opt/bench/src
RUN g++ -O3 -march=x86-64-v3 -fopenmp -std=c++17 \
        -I/opt/ACORN -I/opt/json/include \
        /opt/bench/src/bench_sift1m.cpp -o /opt/bench/bench_sift1m \
        -L/opt/acorn-build/faiss -lfaiss -lopenblas -lz \
        -Wl,-rpath,/opt/acorn-build/faiss

WORKDIR /work
ENTRYPOINT ["/opt/bench/bench_sift1m"]
