function out = Figure8_graph(nTrials,saveOutputs)
close all;
clc;
if nargin < 1, nTrials = 50; end
if nargin < 2, saveOutputs = true; end
validateattributes(nTrials,{'numeric'},{'scalar','integer','nonnegative','finite'});
assert(isscalar(saveOutputs),'saveOutputs must be scalar.');
previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng)); 
rng(10,'twister');

%PARAMETERS
alpha  = 0.27;
beta   = 0.59;
yshift = 0.25;

r = 1;
s = 2;
m = 1;
n = 2;

Rx = m*(r+1)+r;       
Ry = n*(s+1)+s;       
tau = 0.50;

maxIter = 50;
SNRdB   = [20 30 40 10]; 

fprintf('\n============================================================\n');
fprintf('FIGURE 8 -- SNR CONVERGENCE\n');
fprintf('============================================================\n');
fprintf('tau = %.2f\n',tau);
fprintf('trials per SNR = %d\n',nTrials);
Lx = 8;
Ly = 8;

Nx = 256;
Ny = 256;

hx = 2*Lx/Nx;
hy = 2*Ly/Ny;

xg = (-Nx/2:Nx/2-1)*hx;
yg = (-Ny/2:Ny/2-1)*hy;

[XG,YG] = meshgrid(xg,yg);

dfx = 1/(Nx*hx);
dfy = 1/(Ny*hy);

wx = (-Nx/2:Nx/2-1)*dfx;
wy = (-Ny/2:Ny/2-1)*dfy;

[WX,WY] = meshgrid(wx,wy);

phiHat = 0.5 .* (abs(WX+WY) < 1) .* exp(-(pi/4)*(WX-WY).^2);
phase1 = exp(-2*pi*1i*(WX-WY));
phase2 = exp(+2*pi*1i*(WX-WY));
Fhat = phiHat .*(1 + 0.8*phase1 - 0.6*phase2);
Ftrue = real(ifftContinuous(Fhat,hx,hy));
z_idx = -10:10;
X = alpha*z_idx;
Y = yshift + beta*z_idx;

fprintf('X range = [%.3f, %.3f]\n',min(X),max(X));
fprintf('Y range = [%.3f, %.3f]\n',min(Y),max(Y));
errorMask = (abs(XG)<=2) &(abs(YG)<=2);
normF = norm(Ftrue(errorMask),2)*sqrt(hx*hy);
DerivativeMultiplier = zeros(Ny,Nx,6);

DerivativeMultiplier(:,:,1) = 1;
DerivativeMultiplier(:,:,2) = 2*pi*1i*WY;
DerivativeMultiplier(:,:,3) = (2*pi*1i*WY).^2;
DerivativeMultiplier(:,:,4) = 2*pi*1i*WX;
DerivativeMultiplier(:,:,5) = (2*pi*1i*WX).*(2*pi*1i*WY);
DerivativeMultiplier(:,:,6) = (2*pi*1i*WX).*(2*pi*1i*WY).^2;
fprintf('\nComputing noise-free derivative samples of FFT target...\n');

SamplesExact = sampleDerivativesFromSpectrum(Fhat,DerivativeMultiplier, xg,yg,X,Y,hx,hy);

measurementNorm = norm(SamplesExact(:),2);
xnodes = (X(1:m+1)-X(1))/(X(m+1)-X(1));
ynodes = (Y(1:n+1)-Y(1))/(Y(n+1)-Y(1));
A_matrix = buildHermiteMatrix(xnodes,ynodes,Rx,Ry,r,s);
fprintf('Hermite matrix size = %d x %d\n',size(A_matrix,1),size(A_matrix,2));
fprintf('rank = %d, cond = %.6e\n', rank(A_matrix),cond(A_matrix));
solverA = decomposition(A_matrix,'lu');
fprintf('Precomputing Hermite patches...\n');
[patches,coverage] = buildPatchData(xg,yg,X,Y,m,n,Rx,Ry,r,s);
binsPerUnitX = round(1/dfx);
binsPerUnitY = round(1/dfy);
if abs(binsPerUnitX*dfx-1)>1e-12 || ...
   abs(binsPerUnitY*dfy-1)>1e-12
    error('Frequency grid is incompatible with integer shifts.');
end

Galias = buildAliasDenominator(phiHat,binsPerUnitX,binsPerUnitY);
Gmax = max(Galias(:));
Gtol = max(1e-14,1e-12*Gmax);
Galias = max(Galias,Gtol);

fprintf('\nComputing noise-free curve...\n');

ErrorsClean = runIterativeReconstruction( ...
    SamplesExact,Ftrue,phiHat,Galias, ...
    binsPerUnitX,binsPerUnitY, ...
    DerivativeMultiplier,xg,yg,X,Y,hx,hy, ...
    normF,errorMask,solverA,patches,coverage, ...
    tau,maxIter);
nLevels = numel(SNRdB);
TrialErrors = nan(nTrials,maxIter,nLevels);
ActualSNR = nan(nTrials,nLevels);
MeanError = nan(nLevels,maxIter);
StdError = nan(nLevels,maxIter);
MeanNMSE = nan(nLevels,1);
StdNMSE = nan(nLevels,1);
NMSEdB = nan(nLevels,1);
for ss = 1:nLevels
    if nTrials == 0, break; end
    fprintf('\nSNR = %d dB\n',SNRdB(ss));
    for trial = 1:nTrials
        epsilon = randn(size(SamplesExact));
        desiredNoiseNorm = measurementNorm/10^(SNRdB(ss)/20);
        epsilon = epsilon/norm(epsilon(:),2)*desiredNoiseNorm;
        ActualSNR(trial,ss) = 20*log10(measurementNorm/norm(epsilon(:),2));
        SamplesNoisy = SamplesExact + epsilon;
        TrialErrors(trial,:,ss) = runIterativeReconstruction( ...
            SamplesNoisy,Ftrue,phiHat,Galias, ...
            binsPerUnitX,binsPerUnitY, ...
            DerivativeMultiplier,xg,yg,X,Y,hx,hy, ...
            normF,errorMask,solverA,patches,coverage,tau,maxIter).';
        if mod(trial,10)==0 || trial==nTrials
            fprintf('  trial %d / %d completed\n',trial,nTrials);
        end
    end
    E = TrialErrors(:,:,ss);
    MeanError(ss,:) = mean(E,1);
    StdError(ss,:) = std(E,0,1);
    nmse25 = E(:,25).^2;
    MeanNMSE(ss) = mean(nmse25);
    StdNMSE(ss) = std(nmse25,0); 
    NMSEdB(ss) = 10*log10(MeanNMSE(ss));
    assert(abs(MeanError(ss,25)^2) <= MeanNMSE(ss)+1e-12, ...
        'Mean relative error and mean NMSE are inconsistent.');
end
iterAxis = 1:maxIter;
fig = figure('Color','w','Position',[120 100 780 560]);
semilogy(iterAxis,ErrorsClean,'k--','LineWidth',2.0);
hold on;
if nTrials > 0
    for ss = 1:3
        semilogy(iterAxis,MeanError(ss,:),'LineWidth',1.8);
    end
    legend('Noise-free','SNR = 20 dB','SNR = 30 dB','SNR = 40 dB', ...
        'Location','northeast');
else
    legend('Noise-free','Location','northeast');
end
grid on; box on;
xlabel('Iteration','FontSize',14);
ylabel('Relative $L^2$ reconstruction error','Interpreter','latex','FontSize',14);
xlim([1 maxIter]);
ylim([min(1e-3,10^floor(log10(max(min(ErrorsClean),realmin)))) 1]);
ax = gca; ax.FontSize=13; ax.LineWidth=1;
out = struct(ErrorsClean',ErrorsClean,'MeanError',MeanError, ...
    'StdError',StdError,'TrialErrors',TrialErrors,'ActualSNR',ActualSNR, ...
    'SNRdB',SNRdB,'nTrials',nTrials,'tau',tau,'X',X,'Y',Y, ...
    'Nx',Nx,'Ny',Ny,'hx',hx,'hy',hy,'r',r,'s',s,'m',m,'n',n, ...
    'seed',10,'errorRegion',[-2 2 -2 2]);
if saveOutputs
    folder = fullfile(fileparts(mfilename('fullpath')), ...
        sprintf('Figure8_TableI_FFT_%dtrials',nTrials));
    if ~exist(folder,'dir'), mkdir(folder); end
    if nTrials > 0
        writetable(TableI,fullfile(folder,'Table_I.csv'));
    end
    curves = table(iterAxis(:),ErrorsClean,MeanError(1,:).', ...
        MeanError(2,:).',MeanError(3,:).',MeanError(4,:).', ...
        'VariableNames',{'Iteration','NoiseFree','SNR20','SNR30','SNR40','SNR10'});
    writetable(curves,fullfile(folder,'Figure8_curves.csv'));
    if exist('exportgraphics','file')
        exportgraphics(fig,fullfile(folder,'Figure8.png'),'Resolution',600);
        exportgraphics(fig,fullfile(folder,'Figure8.pdf'),'ContentType','vector');
    else
        print(fig,fullfile(folder,'Figure8.png'),'-dpng','-r600');
        print(fig,fullfile(folder,'Figure8.pdf'),'-dpdf','-painters');
    end
    save(fullfile(folder,'Figure8_TableI.mat'),'out');
    fprintf('\nSaved outputs to %s\n',folder);
end
end

function Samples = sampleDerivativesFromSpectrum( ...
    Fhat,Multiplier,xg,yg,X,Y,hx,hy)

nX = numel(X);
nY = numel(Y);
nChannels = size(Multiplier,3);

Samples = zeros(nX,nY,nChannels);

[Xq,Yq] = meshgrid(X,Y);

for c = 1:nChannels

    Dhat = Multiplier(:,:,c).*Fhat;

    D = real(ifftContinuous(Dhat,hx,hy));

    vals = interp2( ...
        xg,yg,D, ...
        Xq,Yq, ...
        'spline',0);

    Samples(:,:,c) = vals.';
end

end

function A = buildHermiteMatrix( ...
    xnodes,ynodes,Rx,Ry,r,s)

ncoef = (Rx+1)*(Ry+1);
nconditions = ...
    numel(xnodes)*numel(ynodes)*(r+1)*(s+1);

if nconditions ~= ncoef
    error('Hermite condition count mismatch.');
end

A = zeros(ncoef,ncoef);
row = 1;

for ii = 1:numel(xnodes)
    for jj = 1:numel(ynodes)
        for k = 0:r
            for l = 0:s

                for a = 0:Rx
                    for b = 0:Ry

                        col = a*(Ry+1)+b+1;

                        if k<=a
                            xterm = ...
                                factorial(a)/factorial(a-k) * ...
                                xnodes(ii)^(a-k);
                        else
                            xterm = 0;
                        end

                        if l<=b
                            yterm = ...
                                factorial(b)/factorial(b-l) * ...
                                ynodes(jj)^(b-l);
                        else
                            yterm = 0;
                        end

                        A(row,col) = xterm*yterm;
                    end
                end

                row = row+1;
            end
        end
    end
end

end

function [patches,coverage] = buildPatchData( ...
    xg,yg,X,Y,m,n,Rx,Ry,r,s)

Nx = numel(xg);
Ny = numel(yg);

nXsamples = numel(X);
nYsamples = numel(Y);

nChannels = (r+1)*(s+1);

coverage = zeros(Ny,Nx);

patches = struct( ...
    'gridLin',{}, ...
    'Eval',{}, ...
    'sampleLin',{}, ...
    'scale',{});

pp = 0;

for i = 1:m:(nXsamples-m)

    for j = 1:n:(nYsamples-n)

        x0 = X(i);
        x1 = X(i+m);

        y0 = Y(j);
        y1 = Y(j+n);

        hxloc = x1-x0;
        hyloc = y1-y0;
        ix = find(xg>=x0 & xg<x1);
        iy = find(yg>=y0 & yg<y1);

        if isempty(ix) || isempty(iy)
            continue;
        end

        [IX,IY] = meshgrid(ix,iy);

        gridLin = ...
            sub2ind([Ny,Nx],IY(:),IX(:));

        [U,V] = meshgrid( ...
            (xg(ix)-x0)/hxloc, ...
            (yg(iy)-y0)/hyloc);

        U = U(:);
        V = V(:);

        Eval = zeros( ...
            numel(U),(Rx+1)*(Ry+1));

        for a = 0:Rx
            for b = 0:Ry
                col = a*(Ry+1)+b+1;
                Eval(:,col) = ...
                    U.^a .* V.^b;
            end
        end

        sampleLin = zeros( ...
            (m+1)*(n+1)*(r+1)*(s+1),1);

        scaleVec = zeros(size(sampleLin));

        rr = 1;

        for ii = 1:m+1
            for jj = 1:n+1
                for k = 0:r
                    for l = 0:s

                        channel = ...
                            k*(s+1)+l+1;

                        sampleLin(rr) = ...
                            sub2ind( ...
                            [nXsamples,nYsamples,nChannels], ...
                            i+ii-1, ...
                            j+jj-1, ...
                            channel);

                        scaleVec(rr) = ...
                            hxloc^k*hyloc^l;

                        rr = rr+1;
                    end
                end
            end
        end

        pp = pp+1;

        patches(pp).gridLin = gridLin;
        patches(pp).Eval = Eval;
        patches(pp).sampleLin = sampleLin;
        patches(pp).scale = scaleVec;

        coverage(gridLin) = coverage(gridLin)+1;
    end
end

end

function G = buildAliasDenominator( ...
    phiHat,binsX,binsY)

[Ny,Nx] = size(phiHat);

G = zeros(Ny,Nx);

for ry = 1:binsY

    iy = ry:binsY:Ny;

    for rx = 1:binsX

        ix = rx:binsX:Nx;

        block = phiHat(iy,ix);

        value = sum(abs(block(:)).^2);

        G(iy,ix) = value;
    end
end

end
function PHhat = projectOntoSIS( ...
    Hhat,phiHat,G,binsX,binsY)

[Ny,Nx] = size(Hhat);

product = Hhat.*conj(phiHat);

numerator = zeros(Ny,Nx);

for ry = 1:binsY

    iy = ry:binsY:Ny;

    for rx = 1:binsX

        ix = rx:binsX:Nx;

        block = product(iy,ix);

        value = sum(block(:));

        numerator(iy,ix) = value;
    end
end

PHhat = phiHat.*(numerator./G);
PHhat(~isfinite(PHhat)) = 0;

end

function Errors = runIterativeReconstruction( ...
    targetSamples,Ftrue,phiHat,Galias, ...
    binsPerUnitX,binsPerUnitY, ...
    DerivativeMultiplier, ...
    xg,yg,X,Y,hx,hy, ...
    normF,errorMask,solverA,patches,coverage, ...
    tau,maxIter)

frec = zeros(size(Ftrue));
Errors = zeros(maxIter,1);

covered = coverage>0;

for iter = 1:maxIter

    if iter==1

        currentSamples = ...
            zeros(size(targetSamples));

    else

        Frechat = fftContinuous(frec,hx,hy);

        currentSamples = ...
            sampleDerivativesFromSpectrum( ...
            Frechat,DerivativeMultiplier, ...
            xg,yg,X,Y,hx,hy);
    end

    residual = ...
        targetSamples-currentSamples;

    H = zeros(size(Ftrue));

    for pp = 1:numel(patches)

        Pp = patches(pp);

        bvec = ...
            residual(Pp.sampleLin).*Pp.scale;

        coeff = solverA\bvec;

        values = Pp.Eval*coeff;

        H(Pp.gridLin) = ...
            H(Pp.gridLin)+values;
    end

    H(covered) = ...
        H(covered)./coverage(covered);

    Hhat = fftContinuous(H,hx,hy);

    PHhat = projectOntoSIS( ...
        Hhat,phiHat,Galias, ...
        binsPerUnitX,binsPerUnitY);

    correction = real( ...
        ifftContinuous(PHhat,hx,hy));

    frec = frec + tau*correction;

    diff =  Ftrue(errorMask)-frec(errorMask);

    Errors(iter) = norm(diff,2)*sqrt(hx*hy)/normF;

end

end

function Fhat = fftContinuous(F,hx,hy)

Fhat = ...
    fftshift(fft2(ifftshift(F))) * ...
    (hx*hy);

end

function F = ifftContinuous(Fhat,hx,hy)

F = ...
    fftshift(ifft2(ifftshift(Fhat))) / ...
    (hx*hy);

end
