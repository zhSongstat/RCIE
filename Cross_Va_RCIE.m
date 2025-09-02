function [best_sigma,best_lambda] = Cross_Va_RCIE(Xdata,ydata,B_0,k,sigma_space,lambda_space)
szXds = size(Xdata);
if nargin < 4; k = 5;       end
if nargin < 5; sigma_space = logspace(-1,1,10); end
if nargin < 6; lambda_space = logspace(-1,1,10);  end
cv = cvpartition(szXds(3), 'KFold', k);
validation_errors = zeros(length(sigma_space), length(lambda_space));
for i = 1:length(sigma_space)
    for j = 1:length(lambda_space)
        sigma = sigma_space(i);
        lambda = lambda_space(j);
        errors = zeros(k, 1);
        for fold = 1:k
            trainIdx = training(cv, fold);
            testIdx = test(cv, fold);
            X_train = Xdata(:,:,trainIdx);
            y_train = ydata(trainIdx);
            X_test = Xdata(:,:,testIdx);
            y_test = ydata(testIdx);
            [B_rcie,rank_hat] = RCIE(X_train, y_train,sigma,lambda,B_0);
            XM = reshape(X_test,[szXds(1)*szXds(2),length(y_test)]);
            errors(fold) = sum((y_test - XM.'*B_rcie(:)).^2)/length(y_test)+rank_hat*(szXds(1)+szXds(2)-rank_hat);
        end
        validation_errors(i,j) = mean(errors);
    end
end
[~, idx] = min(validation_errors(:));
[opt_i, opt_j] = ind2sub(size(validation_errors), idx);
best_sigma = sigma_space(opt_i);
best_lambda = lambda_space(opt_j);
end