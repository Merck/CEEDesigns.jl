# Extracted from tutorials/ConditionalUncertaintyReduction.jl at commit 999a79f791320960031f718eb6b290cd6ab4384f

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", "docs"))

using CSV
using DataFrames
using Plots
using Serialization
using CEEDesigns
using CEEDesigns.GenerativeDesigns
using CEEDesigns: ensemble_to_dataframe, plot_ensemble_pareto
using Random: seed!

seed!(1)
gr()

data = CSV.File(joinpath(@__DIR__, "..", "..", "tutorials", "data", "cns_assays.csv")) |>
       DataFrame

in_silico = ["1uM_PgP_qsar", "100_nM_Mouse_BCRP_qsar", "qsar_mrt"]
physical = [
    "blood_frac_conc",
    "brain_conc",
    "brain_binding",
    "plasma_protein_binding",
    "kpuu",
    "100nM_PgP",
    "1uM_PgP",
    "100nM_BCRP",
]

distances = Dict{String, Any}()
for feature in in_silico
    distances[feature] = QuadraticDistance(; λ = 50)
end
for feature in physical
    distances[feature] = QuadraticDistance(; λ = 200)
end

(; sampler, uncertainty, weights) = DistanceBased(
    data;
    target = "kpuu",
    uncertainty = Variance(),
    similarity = Exponential(; λ = 0.5),
    distance = distances,
)

experiments = Dict(
    "100nM_PgP" => (400.0, 7.0),
    "100nM_BCRP" => (400.0, 7.0),
    "1uM_PgP" => (400.0, 7.0),
    "kpuu" => (4000.0, 21.0),
)

target_condition = Dict("kpuu" => [0.5, 1.0])
taus = [0.6, 0.9]
solver = GenerativeDesigns.DPWSolver(;
    n_iterations = 2_000,
    exploration_constant = 5.0,
    depth = 5,
    tree_in_info = true,
    keep_tree = true,
)

conditions = [
    (data[!, "1uM_PgP_qsar"] .< 2) .& (data[!, "100_nM_Mouse_BCRP_qsar"] .< 2) .&
        (data[!, "kpuu"] .> 0.5),
    (data[!, "1uM_PgP_qsar"] .< 2) .& (data[!, "100_nM_Mouse_BCRP_qsar"] .> 4) .&
        (data[!, "kpuu"] .> 0.5),
    (data[!, "1uM_PgP_qsar"] .> 4) .& (data[!, "100_nM_Mouse_BCRP_qsar"] .< 2) .&
        (data[!, "kpuu"] .> 0.5),
    (data[!, "1uM_PgP_qsar"] .> 4) .& (data[!, "100_nM_Mouse_BCRP_qsar"] .> 4) .&
        (data[!, "kpuu"] .> 0.5),
]

evidence_and_kpuu = []
for condition in conditions
    candidates = sort(data[condition, :], :kpuu)
    isempty(candidates) && error("No CNS assay records match a representative scenario")
    row = first(eachrow(candidates))
    evidence = Evidence(
        "qsar_mrt" => row.qsar_mrt,
        "1uM_PgP_qsar" => row[:"1uM_PgP_qsar"],
        "100_nM_Mouse_BCRP_qsar" => row[:"100_nM_Mouse_BCRP_qsar"],
    )
    push!(evidence_and_kpuu, (evidence, row.kpuu))
end

scenario_names = [
    "Scenario 1",
    "Scenario 2",
    "Scenario 3",
    "Scenario 4",
]

plot_tau = maximum(taus)
cache_dir = joinpath(@__DIR__, "data")
mkpath(cache_dir)

ensemble_dfs = [
    let
        evidence, _ = evidence_and_kpuu[i]
        cache_path = joinpath(cache_dir, "scenario_$(i)_tau_$(plot_tau).jls")
        if isfile(cache_path)
            open(cache_path, "r") do io
                deserialize(io)
            end
        else
            results = perform_ensemble_designs(
                experiments;
                sampler = sampler,
                uncertainty = uncertainty,
                thresholds = 5,
                evidence = evidence,
                weights = weights,
                data = data,
                terminal_condition = (target_condition, plot_tau),
                realized_uncertainty = true,
                solver = solver,
                mdp_options = (;
                    max_parallel = 3,
                    costs_tradeoff = (1.0, 0.0),
                    bigM = 10_000,
                ),
                N = 50,
                thred_set = taus,
            )
            df = ensemble_to_dataframe(results[Float64(plot_tau)])
            open(cache_path, "w") do io
                serialize(io, df)
            end
            df
        end
    end for i in eachindex(evidence_and_kpuu)
]

plots = [
    let
        _, kpuu = evidence_and_kpuu[i]
        df = ensemble_dfs[i]
        p = plot_ensemble_pareto(
            df,
            plot_tau;
            normalization = :per_threshold,
            color = :blues,
            colorbar = false,
            legend = i == firstindex(evidence_and_kpuu) ? :topright : false,
            mlasp_line = (:dash, :red, 2.5),
            left_margin = 2Plots.mm,
            right_margin = 2Plots.mm,
            top_margin = 2Plots.mm,
            bottom_margin = 2Plots.mm,
            tickfontsize = 8,
            guidefontsize = 10,
            legendfontsize = 8,
            titlefontsize = 10,
            annotationfontsize = 8,
        )
        plot!(p; title = "$(scenario_names[i]), kpuu = $(round(kpuu; digits = 3))")
        p
    end for i in eachindex(evidence_and_kpuu)
]

frequency_bar = scatter(
    [0.0],
    [0.0];
    marker_z = [0.5],
    markersize = 0,
    markeralpha = 0,
    color = :blues,
    clims = (0, 1),
    colorbar = true,
    colorbar_title = "Normalized Frequency",
    colorbar_ticks = 0:0.2:1,
    colorbar_tickfontsize = 8,
    colorbar_titlefontsize = 10,
    framestyle = :none,
    xticks = false,
    yticks = false,
    label = "",
)

layout = @layout [grid(2, 2) c{0.12w}]
figure = plot(plots..., frequency_bar; layout, size = (903, 680))
savefig(figure, joinpath(@__DIR__, "conditional_uncertainty.png"))
