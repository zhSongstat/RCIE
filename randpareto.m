function pareto_noise = randpareto(alpha,xm,num_samples)

u = rand(num_samples, 1);
pareto_noise = xm ./ (u .^ (1 / alpha));

