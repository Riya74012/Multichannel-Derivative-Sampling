function out = Figure8_TableI_consistent(useFast,saveOutputs)
% Figure 8 and Table I: reconstruction from noisy Hermite samples

if nargin < 1, useFast = true; end
if nargin < 2, saveOutputs = true; end

N = 4;
X = 0.27*(-24:24);
Y = 0.25 + 0.59*(-12:12);
m = 1; n = 2; r = 1; s = 2;
tau = 0.5;
nq = 16;
plotGrid = linspace(-2,2,161);
nTrials = 50;
snrLevels = [10 20 30 40];
tableNu = 25;
maxNu = 50;
noiseSeed = 10;

previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng));

[p,q] = ndgrid(-N:N);
p = p(:); q = q(:);
nb = numel(p);
u = p + q;
v = p - q;
G = (u==u.').*exp(-pi/2*(v-v.').^2)/(2*sqrt(2));

mx = build_axis(X,m,r,nq);
my = build_axis(Y,n,s,nq);
[B,W] = projection_maps(mx,my,p,q);
Bfine = projection_maps(build_axis(X,m,r,nq+8),build_axis(Y,n,s,nq+8),p,q);
quadChange = 0;
for idx = reshape(1:size(B,2),numel(X)*numel(Y),[])
    quadChange = max(quadChange,norm(B(:,idx)-Bfine(:,idx),'fro') ...
        /max(norm(Bfine(:,idx),'fro'),realmin));
end
assert(quadChange < 1e-10,'Increase projection quadrature order.');

S = measurement_matrix(X,Y,p,q);
T = G\B;
A = T*S;
R = chol(G);
rho = norm(R*(eye(nb)-tau*A)/R);
assert(rho < 1,'The reconstruction operator is not contractive.');

c = zeros(nb,1);
c(p==0 & q==0) = 1;
c(p==1 & q==-1) = 0.8;
c(p==-1 & q==1) = -0.6;
y = S*c;

explicit = @(data) hermite_iteration(data,S,mx,my,W,G,tau,maxNu);
cleanHistory = explicit(y);
fastHistory = reshape(batch_iteration(T*y,A,tau,maxNu),nb,[]);
assert(max(abs(cleanHistory(:)-fastHistory(:))) < 1e-10, ...
    'Explicit and precomputed iterations differ.');

[XE,YE] = ndgrid(plotGrid);
Q = zeros(numel(XE),nb);
for b = 1:nb
    F = generator_value(XE-p(b),YE-q(b));
    Q(:,b) = F(:);
end
w = ([diff(plotGrid) 0] + [0 diff(plotGrid)])/2;
weights = w.'*w;
K = Q.'*(weights(:).*Q);
K = (K+K.')/2;

cleanLocal = relative_error(cleanHistory,c,K);
cleanGlobal = relative_error(cleanHistory,c,G);
assert(all(cleanGlobal <= rho.^(0:maxNu).' + 1e-11), ...
    'Clean iteration violates the contraction bound.');

fprintf('Noise-free local relative errors\n');
for nu = [1 5 10]
    fprintf('nu=%2d : %.10e\n',nu,cleanLocal(nu+1));
end
fprintf('Contraction norm: %.12g\n',rho);
fprintf('Quadrature refinement change: %.3e\n',quadChange);

%% Noisy trials
rng(noiseSeed,'twister');
nLevels = numel(snrLevels);
noiseErrors = zeros(maxNu+1,nTrials,nLevels);
actualSNR = zeros(nTrials,nLevels);
for j = 1:nLevels
    fprintf('SNR = %g dB: %d trials\n',snrLevels(j),nTrials);
    Z = randn(numel(y),nTrials);
    noise = Z.*(norm(y)*10^(-snrLevels(j)/20)./vecnorm(Z));
    actualSNR(:,j) = 20*log10(norm(y)./vecnorm(noise)).';
    Ynoisy = y + noise;
    if useFast
        history = batch_iteration(T*Ynoisy,A,tau,maxNu);
    else
        history = zeros(nb,nTrials,maxNu+1);
        for k = 1:nTrials
            history(:,k,:) = explicit(Ynoisy(:,k));
        end
    end
    E = relative_error(reshape(history,nb,[]),c,K);
    noiseErrors(:,:,j) = reshape(E,nTrials,[]).';
end

%Table I and Figure 8
nmse = reshape(noiseErrors(tableNu+1,:,:),nTrials,nLevels).^2;
meanNMSE = mean(nmse).';
tableI = table(snrLevels(:),meanNMSE,10*log10(meanNMSE),std(nmse).', ...
    'VariableNames',{'SNR_dB','Mean_NMSE','NMSE_dB','Std_NMSE'});
disp(tableI);
meanError = reshape(mean(noiseErrors,2),maxNu+1,nLevels);
rmsError = reshape(sqrt(mean(noiseErrors.^2,2)),maxNu+1,nLevels);

fig = figure('Color','w');
semilogy(1:maxNu,cleanLocal(2:end),'k--','LineWidth',1.8);
hold on;
semilogy(1:maxNu,meanError(2:end,2:end),'LineWidth',1.5);
xlabel('Iteration');
ylabel('Mean local relative L^2 error');
grid on; box on;
ylim([1e-4 1]);
legend('Noise-free','20 dB','30 dB','40 dB','Location','northeast');

out = struct('tableI',tableI,'noiseErrors',noiseErrors,'meanError',meanError, ...
    'rmsError',rmsError,'cleanLocal',cleanLocal,'actualSNR',actualSNR, ...
    'X',X,'Y',Y,'N',N,'tau',tau,'nTrials',nTrials,'plotGrid',plotGrid, ...
    'quadratureOrder',nq,'noiseSeed',noiseSeed,'snrLevels',snrLevels, ...
    'contractionNorm',rho,'quadratureChange',quadChange);

if saveOutputs
    folder = fullfile(fileparts(mfilename('fullpath')),'Figure8_TableI_results');
    if ~exist(folder,'dir'), mkdir(folder); end
    print(fig,fullfile(folder,'Figure8.png'),'-dpng','-r300');
    writetable(tableI,fullfile(folder,'Table_I.csv'));
    curves = array2table([(0:maxNu).' cleanLocal meanError rmsError], ...
        'VariableNames',{'Iteration','Clean','Mean10','Mean20','Mean30', ...
        'Mean40','RMS10','RMS20','RMS30','RMS40'});
    writetable(curves,fullfile(folder,'Figure8_curves.csv'));
    save(fullfile(folder,'Figure8_TableI.mat'),'out');
end
end

function history = hermite_iteration(y,S,mx,my,W,G,tau,steps)
nx = size(mx.H{1},2);
ny = size(my.H{1},2);
c = zeros(size(G,1),1);
history = zeros(numel(c),steps+1);
for nu = 1:steps
    res = reshape(y - S*c,nx,ny,[]);
    Hres = zeros(numel(mx.nodes),numel(my.nodes));
    j = 0;
    for k = 1:numel(mx.H)
        for l = 1:numel(my.H)
            j = j + 1;
            Hres = Hres + mx.H{k}*res(:,:,j)*my.H{l}.';
        end
    end
    c = c + tau*(G\(W*Hres(:)));
    history(:,nu+1) = c;
end
end

function history = batch_iteration(Ty,A,tau,steps)
C = zeros(size(Ty));
history = zeros([size(Ty) steps+1]);
for nu = 1:steps
    C = C + tau*(Ty - A*C);
    history(:,:,nu+1) = C;
end
end

function e = relative_error(C,c,M)
D = C - c;
e = sqrt(max(sum(D.*(M*D),1),0)/(c.'*M*c)).';
end

function a = build_axis(nodes,m,r,nq)
nodes = nodes(:);
assert(all(diff(nodes)>0) && mod(numel(nodes)-1,m)==0, ...
    'Nodes must increase and form whole Hermite blocks.');
degree = (m+1)*(r+1)-1;
nBlocks = (numel(nodes)-1)/m;
[t,w] = gauss_legendre(nq);
t = (t+1)/2;
w = w/2;
[a.nodes,a.weights] = deal(zeros(nBlocks*nq,1));
a.H = cell(1,r+1);
for k = 1:r+1
    a.H{k} = spalloc(nBlocks*nq,numel(nodes),nBlocks*nq*(m+1));
end
for b = 1:nBlocks
    id = (b-1)*m + (1:m+1);
    h = nodes(id(end)) - nodes(id(1));
    u = (nodes(id) - nodes(id(1)))/h;
    V = zeros(degree+1);
    for j = 1:m+1
        for k = 0:r
            for d = k:degree
                V((j-1)*(r+1)+k+1,d+1) = factorial(d)/factorial(d-k)*u(j)^(d-k);
            end
        end
    end
    scales = repmat(h.^(0:r),1,m+1);
    P = V\diag(scales);
    assert(norm((V*P)./scales(:) - eye(degree+1),inf) < 1e-8, ...
        'Hermite cardinal conditions failed.');
    values = t.^(0:degree)*P;
    rows = (b-1)*nq + (1:nq);
    for k = 1:r+1
        a.H{k}(rows,id) = values(:,k:r+1:end);
    end
    a.nodes(rows) = nodes(id(1)) + h*t;
    a.weights(rows) = h*w;
end
end

function [B,W] = projection_maps(mx,my,p,q)
[XQ,YQ] = ndgrid(mx.nodes,my.nodes);
weights = mx.weights*my.weights.';
nxy = size(mx.H{1},2)*size(my.H{1},2);
B = zeros(numel(p),nxy*numel(mx.H)*numel(my.H));
if nargout > 1, W = zeros(numel(p),numel(XQ)); end
for b = 1:numel(p)
    F = weights.*generator_value(XQ-p(b),YQ-q(b));
    if nargout > 1, W(b,:) = F(:).'; end
    j = 0;
    for k = 1:numel(mx.H)
        left = mx.H{k}.'*F;
        for l = 1:numel(my.H)
            M = left*my.H{l};
            B(b,j*nxy+(1:nxy)) = M(:).';
            j = j + 1;
        end
    end
end
end

function S = measurement_matrix(X,Y,p,q)
[XS,YS] = ndgrid(X,Y);
S = zeros(6*numel(XS),numel(p));
for b = 1:numel(p)
    J = generator_derivatives(XS-p(b),YS-q(b));
    S(:,b) = J(:);
end
end

function value = generator_value(x,y)
value = sinc_derivative(x+y,0).*exp(-pi*(x-y).^2);
end

function J = generator_derivatives(x,y)
% Pages: (dx,dy) = (0,0), (0,1), (0,2), (1,0), (1,1), (1,2)
u = x + y;
v = x - y;
S0 = sinc_derivative(u,0); S1 = sinc_derivative(u,1);
S2 = sinc_derivative(u,2); S3 = sinc_derivative(u,3);
E0 = exp(-pi*v.^2);
E1 = -2*pi*v.*E0;
E2 = (4*pi^2*v.^2 - 2*pi).*E0;
E3 = (12*pi^2*v - 8*pi^3*v.^3).*E0;
J = cat(3, ...
    S0.*E0, ...
    S1.*E0 - S0.*E1, ...
    S2.*E0 - 2*S1.*E1 + S0.*E2, ...
    S1.*E0 + S0.*E1, ...
    S2.*E0 - S0.*E2, ...
    S3.*E0 - S2.*E1 - S1.*E2 + S0.*E3);
end

function value = sinc_derivative(u,k)
% Taylor series near zero avoids cancellation.
z = pi*u;
value = zeros(size(z));
near = abs(z) <= 1;
t = z(near);
series = zeros(size(t));
for a = ceil(k/2):16
    series = series + (-1)^a/((2*a+1)*factorial(2*a-k))*t.^(2*a-k);
end
value(near) = pi^k*series;
t = z(~near);
si = sin(t);
co = cos(t);
switch k
    case 0, f = si./t;
    case 1, f = co./t - si./t.^2;
    case 2, f = -si./t - 2*co./t.^2 + 2*si./t.^3;
    case 3, f = -co./t + 3*si./t.^2 + 6*co./t.^3 - 6*si./t.^4;
    otherwise, error('Only sinc derivative orders 0 to 3 are implemented.');
end
value(~near) = pi^k*f;
end

function [z,w] = gauss_legendre(n)
k = (1:n-1).';
beta = k./sqrt(4*k.^2-1);
[V,D] = eig(diag(beta,1) + diag(beta,-1));
[z,i] = sort(diag(D));
w = 2*(V(1,i).').^2;
end