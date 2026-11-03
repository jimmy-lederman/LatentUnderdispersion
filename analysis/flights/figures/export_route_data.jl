# routesdf.csv -- the per-route table behind panels (b) and (c) of the Section 7.1 figure.
#
#   julia --project=. analysis/flights/figures/export_route_data.jl [outdir] [sampledir]
#
# Port of the data cell of figures/flights/structure/Dstructure/makeflightplot.ipynb, which
# built this frame and wrote routesdf.csv for makeflightplot2.ipynb to draw the map from.
# The computation is the notebook's: pool the draws, average D_R over them per route, join
# the airport coordinates, and label each route East or West.
#
# Only the paths changed. The notebook read samplesrevision.jld and sampleD0seedChain101.jld
# from its own directory and wrote the airport table from an absolute path on the author's
# machine; both sample files now sit under output/flights/structure/ with the rest of the
# run output, and the airport table is read from data/flights/.
#
#   samplesrevision.jld        "sampleslst", 2000 pooled draws carrying U_R and D_R
#   sampleD0seedChain101.jld   "routes_R4", the 583 x 4 route table the run was built on
#
# routes_R4 columns are (originnum, destnum, indices, dist); `indices` is the per-route list
# of flight rows and is not needed here, so it is dropped rather than written to CSV.
#
# westward is a LABEL, not a flag, and the notebook's naming inverts: destlon - originlon > 1
# means the destination is further EAST, and that row is labelled "East". Kept exactly so the
# panel's colours and legend come out unchanged.

using CSV, DataFrames, JLD, Statistics, Printf

const ROOT    = abspath(joinpath(@__DIR__, "..", "..", ".."))
const OUT     = length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "draft", "figures", "panels", "flights")
const SAMPDIR = length(ARGS) >= 2 ? ARGS[2] : joinpath(ROOT, "output", "flights", "structure")

function main()
    sfile = joinpath(SAMPDIR, "samplesrevision.jld")
    rfile = joinpath(SAMPDIR, "sampleD0seedChain101.jld")
    for f in (sfile, rfile)
        isfile(f) || error("missing $f -- the Section 7.1 structure samples live in output/flights/structure/")
    end
    mkpath(OUT)

    flightcodes = CSV.read(joinpath(ROOT, "data", "flights", "airportdata.csv"), DataFrame)

    samples = load(sfile, "sampleslst")
    S = length(samples)
    R = length(samples[1]["D_R"])
    D_SR = zeros(Int, S, R)
    for (s, samp) in enumerate(samples)
        D_SR[s, :] = samp["D_R"]
    end
    Dmean = dropdims(mean(D_SR, dims = 1), dims = 1)

    routes_R4 = load(rfile, "routes_R4")
    size(routes_R4, 1) == R ||
        error("routes_R4 has $(size(routes_R4,1)) routes but the draws carry $R")

    df = DataFrame(originnum = Int.(routes_R4[:, 1]),
                   destnum   = Int.(routes_R4[:, 2]),
                   dist      = Int.(routes_R4[:, 4]),
                   Dmean     = Float64.(Dmean))
    df.originlon = flightcodes.lons[df.originnum]
    df.originlat = flightcodes.lats[df.originnum]
    df.destlon   = flightcodes.lons[df.destnum]
    df.destlat   = flightcodes.lats[df.destnum]
    df.westward  = [d - o > 1 ? "East" : "West" for (o, d) in zip(df.originlon, df.destlon)]

    CSV.write(joinpath(OUT, "routesdf.csv"), df)
    @printf("-> %s/routesdf.csv\n", relpath(OUT, ROOT))
    @printf("   %d routes from %d pooled draws; %d East, %d West; mean D %.2f\n",
            R, S, count(==("East"), df.westward), count(==("West"), df.westward), mean(Dmean))
end

main()
