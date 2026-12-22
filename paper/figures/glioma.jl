# Extracted from tutorials/GliomaGrading/GliomaGrading.jl at commit fa6841b381d3a69fb785974b418d6d214af4ddc4

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", "docs"))

using BetaML
using CEEDesigns
using CEEDesigns.StaticDesigns
using CSV
using DataFrames
using MLJ
using Plots
using Random: seed!

gr()

data = CSV.File(joinpath(@__DIR__, "..", "..", "tutorials", "data", "glioma_grading.csv")) |>
    DataFrame
features_clinical = ["Age_at_diagnosis", "Gender", "Race"]
features_mutation = ["IDH1", "TP53", "ATRX", "PTEN", "EGFR", "CIC", "MUC16"]
target = "Grade"

experiments = Dict(
    "TP53" => 3.0 => ["TP53"],
    "EGFR" => 2.0 => ["EGFR"],
    "PTEN" => 4.0 => ["PTEN"],
    "ATRX" => 2.0 => ["ATRX"],
    "IDH1" => 3.0 => ["IDH1"],
    "CIC" => 1.0 => ["CIC"],
    "MUC16" => 2.0 => ["MUC16"],
)

data_typefix = coerce(
    data,
    Dict(name => Multiclass for name in [Symbol.(features_mutation); :Grade; :Gender; :Race]),
)
classifier = @load RandomForestClassifier pkg = BetaML verbosity = -1
model = classifier(; n_trees = 8, max_depth = 5)

seed!(1)
evaluate_experiments(
    experiments,
    model,
    data_typefix[!, Not(target)],
    data_typefix[!, target];
    zero_cost_features = features_clinical,
    measure = LogLoss(),
    resampling = CV(; nfolds = 10),
)

function predict_feature(labels; positive_label, negative_label, sensitivity, specificity)
    predictions = similar(labels, Union{typeof(positive_label), typeof(negative_label)})
    for i in eachindex(labels)
        if labels[i] == positive_label
            predictions[i] = rand() < sensitivity ? positive_label : negative_label
        else
            predictions[i] = rand() < (1 - specificity) ? positive_label : negative_label
        end
    end
    return predictions
end

sensitivity = 0.73
specificity = 0.74
cost = 1
digital_pathology = map(
    x -> x == "LGG" ? "lower grade" : "glioblastoma",
    predict_feature(
        data_typefix[!, target];
        positive_label = "GBM",
        negative_label = "LGG",
        sensitivity,
        specificity,
    ),
)

experiments_with_histology =
    push!(copy(experiments), "digital_pathology" => cost => ["digital_pathology"])
data_with_histology = copy(data_typefix)
data_with_histology.digital_pathology = digital_pathology
data_with_histology = coerce(
    data_with_histology,
    Dict(
        name => Multiclass for
            name in [Symbol.(features_mutation); :Grade; :Gender; :Race; :digital_pathology]
    ),
)

# seed!(1)
performance_with_histology = evaluate_experiments(
    experiments_with_histology,
    model,
    data_with_histology[!, Not(target)],
    data_with_histology[!, target];
    zero_cost_features = features_clinical,
    measure = LogLoss(),
    resampling = CV(; nfolds = 10),
)

experiments_without_histology = copy(experiments_with_histology)
delete!(experiments_without_histology, "digital_pathology")
# seed!(1)
performance_without_histology = evaluate_experiments(
    experiments_without_histology,
    model,
    data_with_histology[!, Not(target)],
    data_with_histology[!, target];
    zero_cost_features = features_clinical,
    measure = LogLoss(),
    resampling = CV(; nfolds = 10),
)

merge!(performance_with_histology, performance_without_histology)
designs_with_histology = efficient_designs(experiments_with_histology, performance_with_histology)
designs_without_histology =
    efficient_designs(experiments_without_histology, performance_without_histology)

figure = scatter(
    map(x -> x[1][1], designs_with_histology),
    map(x -> 1 - x[1][2], designs_with_histology);
    xlabel = "combined cost",
    ylabel = "accuracy",
    label = "w/ histology feature",
    c = CEEDesigns.colorant"rgb(110,206,178)",
    mscolor = nothing,
    guidefontsize = 16,
    titlefontsize = 18,
    legendfontsize = 14,
    tickfontsize = 12,
    fillalpha = 0.2,
    legend = :bottomright,
    size = (800, 600),
)

scatter!(
    figure,
    map(x -> x[1][1], designs_without_histology),
    map(x -> 1 - x[1][2], designs_without_histology);
    label = "w/o histology feature",
    c = CEEDesigns.colorant"rgb(104,140,232)",
    mscolor = nothing,
    fillalpha = 0.15,
    title = "sensitivity = $sensitivity, specificity = $specificity, cost = $cost",
)

savefig(figure, joinpath(@__DIR__, "glioma.png"))
