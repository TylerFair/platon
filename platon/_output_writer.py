import numpy as np

def write_param_estimates_file(samples, best_params, best_lnprob, fit_labels,
                               filename="BestFit.txt", best_fit_nuisance=None):
    output = "#Parameter Lower_error Median Upper_error Best_fit\n"
    if best_fit_nuisance:
        output += "# best_fit_nuisance = {} at the best marginal sample (not joint MAP)\n".format(
            best_fit_nuisance)
    output += "Max_lnprob {}\n".format(best_lnprob)
    
    for i, name in enumerate(fit_labels):
        lower = np.percentile(samples[:, i], 16)
        median = np.median(samples[:, i])
        upper = np.percentile(samples[:, i], 84)
        output += "{} {} {} {} {}\n".format(
            name, median - lower, median, upper - median, best_params[i])

    print(output)
    with open(filename, "w") as f:
        f.write(output)
    
