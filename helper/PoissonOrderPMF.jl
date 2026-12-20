# Poisson order statistic PMFs.

using SpecialFunctions
using LogExpFunctions
using Distributions
#code to compute PMF for Poisson Order Statistic logpmf

function logpmfMaxPoisson(Y,mu,D;compute=true)
    if D == 1
        return logpdf(Poisson(mu), Y)
    else
        llik = logpdf(OrderStatistic(Poisson(mu), D, D), Y)
        if (isinf(llik) || isnan(llik)) && compute
            llik = logprobMax(Y,mu,D)
        end
    end
    return llik
end

function logprobMax(Y,mu,D;precision=1000, maxprecision=4096)
    precision > maxprecision && return -Inf
     #must set precision
     setprecision(BigFloat,precision) do
        mu = big(mu)
        Y = big(Y)
        firstgammas = gamma_inc(Y+1,mu)
        secondgammas = gamma_inc(Y,mu)
        result = logsubexp(D*log(firstgammas[2]), D*log(secondgammas[2]))
        if isinf(result) || isnan(result)
            return logprobMax(Y,mu,D,precision=5*precision, maxprecision=maxprecision)
        else
            return Float64(result)
        end
    end
end

function logprobMedian3(Y,mu;precision=1000)
    #must set precision
    setprecision(BigFloat,precision)
    mu = big(mu)
    Y = big(Y)
    firstgammas = gamma_inc(Y+1,mu)
    secondgammas =gamma_inc(Y,mu)
    result = logsubexp(2*log(firstgammas[2]) + log(1+2*firstgammas[1]), 2*log(secondgammas[2]) + log(1+2*secondgammas[1]))
    if isinf(result) || isnan(result)
        return logprobMedian(Y,mu,precision=5*precision, maxprecision=maxprecision)
    else
        return Float64(result)
    end
end

function logprobOrderStatisticPoisson(Y,mu,D,j;precision=1000, maxprecision=4096)
    precision > maxprecision && return -Inf
    #This is based on the alternative form of (2.1.3) on page 10 of David's Order Statistics
    #must set precision
    setprecision(BigFloat,precision)
    mu = big(mu)
    Y = big(Y)
    firstgammas = gamma_inc(Y+1,mu)
    secondgammas = gamma_inc(Y,mu)

    cdf1 = 0 #first term is log(choose(j-1,j-1))
    cdf2 = 0
    for i in 1:(D-j)
        part1 = logabsbinomial(j+i-1,j-1)[1] + i*log(firstgammas[1])
        part2 = logabsbinomial(j+i-1,j-1)[1] + i*log(secondgammas[1])
        #result = logsumexp(result, logsubexp(part1,part2))
        cdf1 = logsumexp(cdf1, part1)
        cdf2 = logsumexp(cdf2, part2)
    end
    result = logsubexp(j*log(firstgammas[2]) + cdf1, j*log(secondgammas[2]) + cdf2)
    if isinf(result) || isnan(result)
        return logprobOrderStatisticPoisson(Y,mu,D,j,precision=5*precision, maxprecision=maxprecision)
    else
        return Float64(result)
    end
end

function logpmfOrderStatPoisson(Y,mu,D,j;compute=true)
    if D == 1
        return logpdf(Poisson(mu), Y)
    end
    dist = Poisson(mu)
    llik = logpmf_orderstat_grid_cached(cdf(dist, Y), pdf(dist, Y), D, j, logpdf(dist, Y))
    if isnan(llik) || isinf(llik)
        llik = logpdf(OrderStatistic(dist, D, j), Y)
        if (isinf(llik) || isnan(llik)) && compute
            llik = logprobOrderStatisticPoisson(Y,mu,D,j)
        end
    end
    return llik
end

function logpmfOrderStatPoissonVec(Y, mu, Dlist, jlist; compute=true)
    n = length(Dlist)
    result = Vector{Float64}(undef, n)
    @inbounds for d in 1:n
        val = logpmfOrderStatPoisson(Y, mu, Dlist[d], jlist[d], compute=compute)
        result[d] = val
        if isinf(val) || isnan(val)
            result[d+1:end] .= -Inf
            break
        end
    end
    return result
end

