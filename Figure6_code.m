function out = Figure8_graph(nTrials,saveOutputs)
% Figure 6
if nargin < 1, nTrials = 50; end
if nargin < 2, saveOutputs = true; end
close all;
clc;
validateattributes(nTrials,{'numeric'},{'scalar','integer','nonnegative','finite'});

previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng));
rng(10,'twister');

alpha = 0.27;
beta = 0.59;
yshift = 0.25;
r = 1; s = 2;
m = 1; n = 2;
tau = 0.5;
maxIter = 50;
tableIter = 25;
SNRdB = [20 30 40 10];  
L = 8;
N = 256;
h = 2*L/N;
xg = (-N/2:N/2-1)*h;
w = (-N/2:N/2-1)/(N*h);
[WX,WY] = meshgrid(w);
[XG,YG] = meshgrid(xg);

M.xg = xg;
M.dA = h^2;
M.phiHat = 0.5*(abs(WX+WY) < 1).*exp(-(pi/4)*(WX-WY).^2);

shift = exp(-2i*pi*(WX-WY));
Fhat = M.phiHat.*(1 + 0.8*shift - 0.6*conj(shift));
Ftrue = ift(Fhat,M.dA);
mask = abs(XG) <= 2 & abs(YG) <= 2;

M.D = zeros(N,N,(r+1)*(s+1));
c = 0;
for k = 0:r
    for l = 0:s
        c = c + 1;
        M.D(:,:,c) = (2i*pi*WX).^k.*(2i*pi*WY).^l;
    end
end

idx = -10:10;
M.X = alpha*idx;
M.Y = yshift + beta*idx;

[M.Px,Vx] = hermite_operators(xg,M.X,m,r);
[M.Py,Vy] = hermite_operators(xg,M.Y,n,s);

M.bins = N*h;
G = periodize(M.phiHat.^2,M.bins);
M.G = max(G,max(1e-14,1e-12*max(G(:))));

fprintf('tau = %.2f, trials per SNR = %d\n',tau,nTrials);
fprintf('Hermite matrix condition number: %.6e\n',cond(Vx)*cond(Vy));

samples = sample_derivatives(Fhat,M);
sampleNorm = norm(samples(:));

fprintf('Noise-free reconstruction\n');
errorsClean = reconstruct(samples,Ftrue,mask,M,tau,maxIter);

nLevels = numel(SNRdB);
trialErrors = zeros(nTrials,maxIter,nLevels);
actualSNR = zeros(nTrials,nLevels);
for j = 1:nLevels
    fprintf('SNR = %d dB\n',SNRdB(j));
    for t = 1:nTrials
        noise = randn(size(samples));
        noise = noise/norm(noise(:))*(sampleNorm/10^(SNRdB(j)/20));
        actualSNR(t,j) = 20*log10(sampleNorm/norm(noise(:)));
        trialErrors(t,:,j) = reconstruct(samples+noise,Ftrue,mask,M,tau,maxIter);
        if mod(t,10) == 0 || t == nTrials
            fprintf('  trial %d / %d completed\n',t,nTrials);
        end
    end
end

meanError = reshape(mean(trialErrors,1),maxIter,nLevels).';
stdError = reshape(std(trialErrors,0,1),maxIter,nLevels).';

iter = (1:maxIter).';
fig = figure('Color','w','Position',[120 100 780 560]);
semilogy(iter,errorsClean,'k--','LineWidth',2);
hold on;
labels = {'Noise-free'};
if nTrials > 0
    semilogy(iter,meanError(1:3,:).','LineWidth',1.8);
    labels = [labels {'SNR = 20 dB','SNR = 30 dB','SNR = 40 dB'}];
end
legend(labels,'Location','northeast');
grid on; box on;
set(gca,'FontSize',13,'LineWidth',1);
xlabel('Iteration','FontSize',14);
ylabel('Relative $L^2$ reconstruction error','Interpreter','latex','FontSize',14);
xlim([1 maxIter]);
ylim([min(1e-3,10^floor(log10(max(min(errorsClean),realmin)))) 1]);
out = struct('ErrorsClean',errorsClean,'MeanError',meanError, ...
    'StdError',stdError,'TrialErrors',trialErrors,'ActualSNR',actualSNR, ...
    'SNRdB',SNRdB,'nTrials',nTrials,'tau',tau,'X',M.X,'Y',M.Y, ...
    'Nx',N,'Ny',N,'hx',h,'hy',h,'r',r,'s',s,'m',m,'n',n, ...
    'seed',10,'errorRegion',[-2 2 -2 2]);
out.TableI = tableI;

if saveOutputs
    folder = fullfile(fileparts(mfilename('fullpath')), ...
        sprintf('Figure8_TableI_FFT_%dtrials',nTrials));
    if ~exist(folder,'dir'), mkdir(folder); end
    exportgraphics(fig,fullfile(folder,'Figure8.png'),'Resolution',600);
    exportgraphics(fig,fullfile(folder,'Figure8.pdf'),'ContentType','vector');
    if nTrials > 0
        writetable(tableI,fullfile(folder,'Table_I.csv'));
    end
    curves = array2table([iter errorsClean meanError.'], ...
        'VariableNames',{'Iteration','NoiseFree','SNR20','SNR30','SNR40','SNR10'});
    writetable(curves,fullfile(folder,'Figure8_curves.csv'));
    save(fullfile(folder,'Figure8_TableI.mat'),'out');
    fprintf('Saved outputs to %s\n',folder);
end
end

function err = reconstruct(target,Ftrue,mask,M,tau,maxIter)
f = zeros(size(Ftrue));
err = zeros(maxIter,1);
for iter = 1:maxIter
    res = target - sample_derivatives(ft(f,M.dA),M);
    H = zeros(size(f));
    c = 0;
    for k = 1:numel(M.Px)
        for l = 1:numel(M.Py)
            c = c + 1;
            H = H + M.Py{l}*res(:,:,c).'*M.Px{k}.';
        end
    end
    PHhat = M.phiHat.*periodize(ft(H,M.dA).*M.phiHat,M.bins)./M.G;
    f = f + tau*ift(PHhat,M.dA);
    err(iter) = norm(Ftrue(mask)-f(mask))/norm(Ftrue(mask));
end
end

function S = sample_derivatives(Fhat,M)
[Xq,Yq] = meshgrid(M.X,M.Y);
S = zeros(numel(M.X),numel(M.Y),size(M.D,3));
for c = 1:size(M.D,3)
    F = ift(M.D(:,:,c).*Fhat,M.dA);
    S(:,:,c) = interp2(M.xg,M.xg,F,Xq,Yq,'spline',0).';
end
end

function [P,V] = hermite_operators(g,X,m,r)

degree = (m+1)*(r+1)-1;
t = (X(1:m+1)-X(1))/(X(m+1)-X(1));
V = zeros(degree+1);
for i = 1:m+1
    for k = 0:r
        for a = k:degree
            V((i-1)*(r+1)+k+1,a+1) = factorial(a)/factorial(a-k)*t(i)^(a-k);
        end
    end
end
P = repmat({zeros(numel(g),numel(X))},1,r+1);
for i = 1:m:numel(X)-m
    len = X(i+m) - X(i);
    in = find(g >= X(i) & g < X(i+m));
    u = (g(in) - X(i))/len;
    basis = (u(:).^(0:degree))/V;
    for k = 0:r
        P{k+1}(in,i:i+m) = len^k*basis(:,k+1:r+1:end);
    end
end
end

function P = periodize(A,b)
n = size(A,1)/b;
S = sum(sum(reshape(A,b,n,b,n),2),4);
P = repmat(reshape(S,b,b),n,n);
end

function F = ft(f,dA)
F = fftshift(fft2(ifftshift(f)))*dA;
end

function f = ift(F,dA)
f = real(fftshift(ifft2(ifftshift(F))))/dA;
end
