%% demo
clc,clear
d1 = 20;d2 = 20;r=2;
n = 2000;

%% generate data
Xds = randn(d1,d2,n);
B_star = randn(d1,r)*randn(r,d2);
XM = reshape(Xds,[d1*d2,n]); 
yds=XM.'*B_star(:)+randn([n,1]);%randcau(0,1,n,1);%randlap(n,1);%trnd(3,[n,1]);%randn([n,1]);
B_0 = reshape(inv(XM*XM.'+1e-5*eye([d1*d2,d1*d2]))*XM*yds,[d1,d2]);
%%
% [best_sigma_RCIE,best_lambda_RCIE] = Cross_Va_RCIE(Xds,yds,B_0); % CV
best_sigma_RCIE = 5;
best_lambda_RCIE = 2*sqrt(max([d1,d2])/n);
%%
[B_rcie,Est_rank_RCIE] = RCIE(Xds,yds,best_sigma_RCIE,best_lambda_RCIE);
Est_Err_RCIE = norm(B_rcie(:)-B_star(:));
%%
[B_arcie,Est_rank_ARCIE] = ARCIE(Xds,yds,best_sigma_RCIE,best_lambda_RCIE);
Est_Err_ARCIE = norm(B_arcie(:)-B_star(:));

