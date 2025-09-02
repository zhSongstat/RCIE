%% Adaptive nuclear norm Regularized correntropy induced estimator
function [B,rank] = ARCIE(Xds,yds,sigma,lambda,B_0,w,los_lipC,insweep,kappa,tol,err)
%% Data should be centerized
szXds = size(Xds);
XM = reshape(Xds,[szXds(1)*szXds(2),szXds(3)]);
%% parameter setting
if nargin < 4;  lambda = sqrt(max([szXds(1),szXds(2)])./szXds(3));       end
if nargin < 5;  B_0 = reshape(inv(XM*XM.'+1e-5*eye([szXds(1)*szXds(2),szXds(1)*szXds(2)]))*XM*yds,[szXds(1),szXds(2)]);   end
if nargin < 6;  w = ones(min([szXds(1),szXds(2)]),1);       end
if nargin < 7;  los_lipC = 2;                      end
if nargin < 8;  insweep = 200;                   end
if nargin < 9;  kappa = 1.1;                      end
if nargin < 10;  tol = 1e-5;                    end
if nargin < 11;  err = 1e-6;                    end
mu = kappa*los_lipC;
loss_value = sigma^2.*(1-exp(-(yds-XM.'*B_0(:)).^2 ./ sigma^2));
[~,S,~] = svd(B_0);
f_current = sum(loss_value)/szXds(3)  + lambda*sum(S(:));
k = 0;B = B_0;
while k < 500
    k = k+1;
    B_k = B;
    for ins = 1:insweep    
        f_previous = f_current;
%         epsilon = yds-XM.'*B_k(:);
%         gra_loss = (diag(-2.*epsilon.*exp(-(epsilon.^2)./sigma^2))*(XM.')).';
%         gra_loss = mean(reshape(gra_loss,[szXds]),3);
        gra_loss = zeros(szXds(1),szXds(2));
        for i = 1:szXds(3)
            Xi = Xds(:,:,i);
            epsilon_i = yds(i)-Xi(:).'*B_k(:);
            gra_loss = gra_loss - (2*epsilon_i*exp(-epsilon_i^2/sigma^2)).*Xi;
        end
        G = B_k - (gra_loss./szXds(3))./mu;
        [B,tnn,rank,w] = prox_ann(G,w,lambda/mu);
        loss_value = sigma^2.*(1-exp(-(yds-XM.'*B(:)).^2 ./ sigma^2));
        f_current = sum(loss_value)/szXds(3)  + lambda*tnn;
        if norm(f_current-f_previous)/norm(f_current + f_previous)<tol
           break;
        end
    end
    if norm(B_k(:)-B(:))<err
        break ;
    end
end

