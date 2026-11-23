using Documenter, MultiscaleFilterBanks
using Documenter: Remotes

# GR (the Plots backend of the examples) must not open a window.
ENV["GKSwstype"] = "100"

DocMeta.setdocmeta!(
    MultiscaleFilterBanks, :DocTestSetup,
    :(using MultiscaleFilterBanks, Random); recursive = true
)

makedocs(;
    modules = [MultiscaleFilterBanks],
    sitename = "MultiscaleFilterBanks.jl",
    # The repository has no `origin` remote in a fresh local clone, and
    # Documenter derives source links from it, so name it explicitly.
    repo = Remotes.GitHub("hakkelt", "MultiscaleFilterBanks.jl"),
    authors = "Tamás Hakkel",
    format = Documenter.HTML(;
        canonical = "https://hakkelt.github.io/MultiscaleFilterBanks.jl",
    ),
    pages = [
        "Home" => "index.md",
        "How-to guides" => [
            "Build a transform on the engine" => "howto_engine.md",
            "Choose and write mask kinds" => "howto_masks.md",
            "Work with filter pairs" => "howto_filters.md",
            "Thread a transform" => "howto_threading.md",
            "Run on a GPU" => "howto_gpu.md",
        ],
        "Explanation" => [
            "Filter pairs and pyramids" => "theory.md",
            "How the engine computes" => "engine.md",
        ],
        "Reference" => "api.md",
    ],
    checkdocs = :public,
)

deploydocs(;
    repo = "github.com/hakkelt/MultiscaleFilterBanks.jl",
    devbranch = "master",
)
