function [X,tnn,trank] = prox_snn(Y,rho)
[n1,n2] = size(Y);
X = zeros(n1,n2);
tnn = 0;
trank = 0;  
[U,S,V] = svd(Y,'econ');
S = diag(S);
r = length(find(S>rho));
if r>=1
    S = S(1:r)-rho;
    X = U(:,1:r)*diag(S)*V(:,1:r)';
    tnn = tnn+sum(S);
    trank = max(trank,r);
end

