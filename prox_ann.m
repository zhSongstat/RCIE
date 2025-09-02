function [X,tnn,trank,ww] = prox_ann(Y,w,rho)

[n1,n2] = size(Y);
X = zeros(n1,n2);
tnn = 0;
trank = 0;
        

[U,S,V] = svd(Y,'econ');
S = diag(S);
ww = 1./(S+1e-3);
threshold_value = w*rho ;
r = length(find(S>threshold_value));
if r>=1
    S = S(1:r)-threshold_value(1:r);
    X(:,:,1) = U(:,1:r)*diag(S)*V(:,1:r)';
    tnn = tnn+sum(S);
    trank = max(trank,r);
end


