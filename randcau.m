function r=randcau(mu,gamma,m,n)
u=rand(m,n)-0.5;
v=gamma .*tan(pi * u);
r = mu + v;