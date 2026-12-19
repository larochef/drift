# drift in a container: the backend and its page, on port 4321. Runtimes
# (sd-cpp, llama.cpp) are installed from the page once it runs. Not in the
# image: ffmpeg (video stills and the runner's videos need it) and the drift
# runner's GPU kernels, which are built against a ROCm tree.
# The build brings its own Node.js, which needs glibc and libatomic.
FROM eclipse-temurin:25-jdk AS build
COPY . /root/data
WORKDIR /root/data
RUN apt-get update && apt-get install -y --no-install-recommends curl libatomic1 \
  && rm -rf /var/lib/apt/lists/*
RUN ./mill --no-server backend.universalStage

FROM eclipse-temurin:25-jre

COPY --from=build /root/data/out/backend/universalStage.dest /opt/drift

RUN chmod +x /opt/drift/bin/backend
USER 1001
WORKDIR /opt/drift

EXPOSE 4321

ENTRYPOINT ["/opt/drift/bin/backend"]
