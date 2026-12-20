# Negative binomial order statistic PMFs.

#using Distributions
#using QuadGK
using SpecialFunctions
using LogExpFunctions
using HypergeometricFunctions

function log_incomplete_beta3(a, b, x; precision=64, maxprecision=4096)
    # innermost of the BigFloat chain, and it recursed on ANY pFq failure with no ceiling
    precision > maxprecision && return -Inf
    setprecision(BigFloat,precision)
    a = BigFloat(a)
    b = BigFloat(b)
    x = BigFloat(x)
    #println("inner: ", precision, " ", a, " ", b)
    try
        return a*log(x) + log(pFq((a, 1-b,), (a+1,), x)) - log(a) - log(beta(a,b))
    catch ex
        return log_incomplete_beta3(a,b,x;precision=5*precision, maxprecision=maxprecision)
    end
end

function logprobmaxnb(Y,r,p,D;precision=1000)
    #println("outer: ", precision, " ", a, " ", b)
    first =D*log_incomplete_beta3(r,Y+1,p,precision=precision)
    second =D*log_incomplete_beta3(r,Y,p,precision=precision)
    result = logsubexp(first, second)
    
    if isinf(result) || isnan(result) || first >= 0 || second >= 0
        return logprobmaxnb(Y,r,p,D;precision=precision*5)
    else
        return Float64(result)
    end
    #return 0
end

function logpmfMaxNegBin(Y,r,p,D;compute=true)
    llik = logpdf(OrderStatistic(NegativeBinomial(r,p), D, D), Y)
    if (isinf(llik) || isnan(llik)) && compute
            llik = logprobmaxnb(Y,r,p,D)
            if llik == 0
                    println(Y, " ", r, " ", p)
                    throw("missed low error")
            end
    end
    return llik
end

#need to do: implement median

function logprobOrderStatisticNB(Y,r,p,D,j;precision=100, maxprecision=4096)
    precision > maxprecision && return -Inf
    #This is based on the alternative form of (2.1.3) on page 10 of David's Order Statistics
    #must set precision
    setprecision(BigFloat,precision)
    r = big(r)
    p = big(p)
    Y = big(Y)
    firstbeta = log_incomplete_beta3(r,Y+1,p,precision=precision,maxprecision=maxprecision)
    secondbeta = log_incomplete_beta3(r,Y,p,precision=precision,maxprecision=maxprecision)
    #println(firstbeta, " ", secondbeta)
    if firstbeta >= 0 || secondbeta >= 0
        return logprobOrderStatisticNB(Y,r,p,D,j,precision=5*precision, maxprecision=maxprecision)
    end
    firstbeta_comp = log1mexp(firstbeta)
    secondbeta_comp = log1mexp(secondbeta)
    cdf1 = 0 #first term is log(choose(j-1,j-1))
    cdf2 = 0
    for i in 1:(D-j)
        part1 = logabsbinomial(j+i-1,j-1)[1] + i*firstbeta_comp
        part2 = logabsbinomial(j+i-1,j-1)[1] + i*secondbeta_comp
        #result = logsumexp(result, logsubexp(part1,part2))
        cdf1 = logsumexp(cdf1, part1)
        cdf2 = logsumexp(cdf2, part2)
    end
    
    result = logsubexp(j*firstbeta + cdf1, j*secondbeta + cdf2)
    if isinf(result) || isnan(result)
        return logprobOrderStatisticNB(Y,r,p,D,j,precision=5*precision, maxprecision=maxprecision)
    else
        return Float64(result)
    end
end

function logpmfOrderStatNegBin(Y,r,p,D,j;compute=true)
    if D == 1
        return logpdf(NegativeBinomial(r,p), Y)
    end
    dist = NegativeBinomial(r,p)
    llik = logpmf_orderstat_grid_cached(cdf(dist, Y), pdf(dist, Y), D, j, logpdf(dist, Y))
    if isnan(llik) || isinf(llik)
        llik = logpdf(OrderStatistic(dist, D, j), Y)
        if (isinf(llik) || isnan(llik)) && compute
            llik = logprobOrderStatisticNB(Y,r,p,D,j)
            if llik == 0
                println(Y, " ", r, " ", p)
                throw("missed low error")
            end
        end
    end
    return llik
end

