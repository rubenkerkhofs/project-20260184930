# Container used for the replication package (also usable on Code Ocean).
#   docker build -t prisk .
#   docker run --rm -v "$PWD/data/external:/prisk/data/external" -v "$PWD/results:/prisk/results" prisk make all
FROM condaforge/miniforge3:24.11.3-0

WORKDIR /prisk
COPY environment.yml pyproject.toml requirements.txt README.md LICENSE ./
COPY src ./src
RUN mamba env update -n base -f environment.yml && conda clean -afy \
 && pip install --no-deps -e .

COPY . .
CMD ["make", "all"]
