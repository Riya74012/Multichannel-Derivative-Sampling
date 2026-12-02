function out = figure5_hermite_projection_corrected(makePlots, saveOutputs)
% Simmulation 1: sinc Hermite/projection reconstruction

if nargin < 1, makePlots = true; end
if nargin < 2, saveOutputs = true; end

N = 3;
centers = -N:N;
X = 0.15 + 0.35*(-10:10);
Y = 0.10 + 0.40*(-10:10);
m = 2; n = 2; r = 1; s = 1;
maxNu = 20;
plotNu = [1 5 10];
nq = 32;
g = linspace(-2,2,161);
assert(N >= 1 && maxNu >= max(plotNu));

%Hermite operators
mx = build_axis(X,centers,m,r,nq);
my = build_axis(Y,centers,n,s,nq);
quadChange = max(map_change(mx,build_axis(X,centers,m,r,nq+8)), ...
                 map_change(my,build_axis(Y,centers,n,s,nq+8)));
assert(quadChange < 1e-10,'Projection quadrature has not stabilized.');
hermiteCheck = max(mx.check,my.check);

rho = norm(eye(numel(centers)^2) - kron(my.A,mx.A));
assert(rho < 1,'Iteration is not contractive. Enlarge the sampling window.');

[q,qParts] = ideal_q(X,Y,m,n,r,s);
lambda = @(K) max(0,min(1,min(real(eig((K+K')/2)))));
eta = max(0,1 - lambda(mx.K)*lambda(my.K));

fprintf('\nFIGURE 5: SINC HERMITE/PROJECTION RECONSTRUCTION\n');
fprintf('Hermite degree: x=%d, y=%d; derivative orders: 0:%d, 0:%d\n', ...
    (m+1)*(r+1)-1,(n+1)*(s+1)-1,r,s);
fprintf('Sample nodes: %d x %d; unknown coefficients: %d x %d\n', ...
    numel(X),numel(Y),numel(centers),numel(centers));
fprintf('Sampling rectangle: [%.4f,%.4f] x [%.4f,%.4f]\n',X(1),X(end),Y(1),Y(end));
fprintf('Hermite constraint check: %.3e\n',hermiteCheck);
fprintf('Projection quadrature refinement: %.3e\n',quadChange);
fprintf('Ideal infinite-domain q: %.12g\n',q);
fprintf('Finite-window tail term eta: %.12g\n',eta);
fprintf('Finite-window q+eta estimate: %.12g\n',q+eta);
fprintf('Computed finite-operator L2 norm rho: %.12g\n',rho);

%Target: sinc(x)sinc(y) + sinc(x-1)sinc(y+1)
Cref = zeros(numel(centers));
Cref(centers==0,centers==0) = 1;
Cref(centers==1,centers==-1) = 1;
data = cell(r+1,s+1);
for k = 1:r+1
    for l = 1:s+1
        data{k,l} = mx.S{k}*Cref*my.S{l}';
    end
end
Q = sinc_value(g(:)-centers,0);
Ftrue = (Q*Cref*Q')';
l2 = @(F) sqrt(trapz(g,trapz(g,abs(F).^2,2)));

%% Iteration
nu = (0:maxNu)';
[globalError,localError,residual] = deal(zeros(maxNu+1,1));
C = zeros(numel(centers));
C_history = zeros([size(C) maxNu+1]);
snapshots = cell(size(plotNu));
res = data;
dataNorm = norm(cellfun(@(d) norm(d,'fro'),data(:)));

fprintf('\n nu   updates       global L2          local L2        data residual\n');
for j = 1:maxNu+1
    correction = zeros(size(C));
    for k = 1:r+1
        for l = 1:s+1
            correction = correction + mx.B{k}*res{k,l}*my.B{l}';
        end
    end
    C = C + correction;
    for k = 1:r+1
        for l = 1:s+1
            res{k,l} = data{k,l} - mx.S{k}*C*my.S{l}';
        end
    end
    C_history(:,:,j) = C;
    F = (Q*C*Q')';
    globalError(j) = norm(C-Cref,'fro')/norm(Cref,'fro');
    localError(j) = l2(F-Ftrue)/l2(Ftrue);
    residual(j) = norm(cellfun(@(d) norm(d,'fro'),res(:)))/max(dataNorm,realmin);
    snapshots(plotNu==nu(j)) = {F};
    fprintf('%3d   %3d       %.10e    %.10e    %.10e\n', ...
        nu(j),j,globalError(j),localError(j),residual(j));
end
bound = rho.^(nu+1);
assert(all(globalError <= bound+1e-11),'Errors violate the contraction bound.');

%% Output
out = struct('N',N,'centers',centers,'X',X,'Y',Y,'m',m,'n',n,'r',r,'s',s, ...
    'nu',nu,'updateCount',nu+1,'plotNu',plotNu, ...
    'globalRelativeL2',globalError,'localRelativeL2',localError, ...
    'relativeSampleResidual',residual,'rho',rho,'idealQ',q,'qParts',qParts, ...
    'tailEta',eta,'finiteQEstimate',q+eta,'finiteOperatorBound',bound, ...
    'quadratureOrder',nq,'quadratureChange',quadChange, ...
    'hermiteConstraintResidual',hermiteCheck,'C_history',C_history, ...
    'plotGrid',g,'Ftrue',Ftrue);
out.snapshots = snapshots;

if saveOutputs
    folder = fullfile(fileparts(mfilename('fullpath')),'figure5_results');
    if ~exist(folder,'dir'), mkdir(folder); end
    out.outputFolder = folder;
    write_errors(fullfile(folder,'figure5_errors.csv'),out);
    save(fullfile(folder,'figure5_results.mat'),'out');
end

if makePlots
    f1 = draw_surfaces(out);
    if saveOutputs, save_figure(f1,folder,'figure5_pointwise_errors'); end
    f2 = draw_convergence(out);
    if saveOutputs, save_figure(f2,folder,'figure5_convergence'); end
end

fprintf('\nValues for the figure caption:\n');
for k = plotNu
    fprintf('nu=%d: global L2=%.8e, local L2=%.8e\n',k,globalError(k+1),localError(k+1));
end
if saveOutputs, fprintf('Output folder: %s\n',folder); end
end

function a = build_axis(nodes,centers,m,r,nq)
nodes = nodes(:);
assert(all(diff(nodes)>0) && mod(numel(nodes)-1,m)==0, ...
    'Nodes must increase and form whole Hermite blocks.');
degree = (m+1)*(r+1)-1;
nb = (numel(nodes)-1)/m;
[t,w] = gauss_legendre(nq);
t = (t+1)/2;
w = w/2;
[qn,qw] = deal(zeros(nq*nb,1));
H = repmat({zeros(nq*nb,numel(nodes))},1,r+1);
a.check = 0;
for b = 1:nb
    id = (b-1)*m + (1:m+1);
    h = nodes(id(end)) - nodes(id(1));
    u = (nodes(id) - nodes(id(1)))/h;
    V = zeros(degree+1);
    for j = 1:m+1
        for k = 0:r
            for p = k:degree
                V((j-1)*(r+1)+k+1,p+1) = factorial(p)/factorial(p-k)*u(j)^(p-k);
            end
        end
    end
    scales = repmat(h.^(0:r),1,m+1);
    P = V\diag(scales);
    a.check = max(a.check,norm((V*P)./scales(:) - eye(degree+1),inf));
    values = t.^(0:degree)*P;
    rows = (b-1)*nq + (1:nq);
    for k = 1:r+1
        H{k}(rows,id) = values(:,k:r+1:end);
    end
    qn(rows) = nodes(id(1)) + h*t;
    qw(rows) = h*w;
end
assert(a.check < 1e-8,'Hermite cardinal conditions failed.');

% The integer shifts of sinc are orthonormal, so the Gram matrix is I.
Q = sinc_value(qn-centers,0);
W = Q'.*qw';
a.K = W*Q;
a.A = zeros(numel(centers));
for k = 1:r+1
    a.S{k} = sinc_value(nodes-centers,k-1);
    a.B{k} = W*H{k};
    a.A = a.A + a.B{k}*a.S{k};
end
end

function v = sinc_value(z,k)
if k == 0
    v = ones(size(z));
    i = z ~= 0;
    v(i) = sin(pi*z(i))./(pi*z(i));
elseif k == 1
    v = zeros(size(z));
    i = abs(z) >= 1e-4;
    t = z(i);
    v(i) = (pi*t.*cos(pi*t) - sin(pi*t))./(pi*t.^2);
    t = z(~i);
    v(~i) = -(pi^2/3)*t + (pi^4/30)*t.^3 - (pi^6/840)*t.^5;
else
    error('Only sinc derivative orders 0 and 1 are implemented.');
end
end

function [q,parts] = ideal_q(X,Y,m,n,r,s)
% Valid only for m=n=2, r=s=1 and uniform nodes.
uniform = @(x) max(abs(diff(x)-mean(diff(x)))) <= 1e-10;
if ~isequal([m n r s],[2 2 1 1]) || ~uniform(X) || ~uniform(Y)
    warning('Ideal Hermite constants need recalculation; rho is still computed.');
    q = NaN;
    parts = nan(1,3);
    return
end
c = sqrt(4040501/500807898759168000);
qx = c*(pi*max(X(m+1:end)-X(1:end-m)))^6;
qy = c*(pi*max(Y(n+1:end)-Y(1:end-n)))^6;
parts = [qx qy qx*qy];
q = sum(parts);
end

function v = map_change(a,b)
v = norm(a.K-b.K);
for k = 1:numel(a.B)
    v = max(v,norm(a.B{k}-b.B{k}));
end
end

function [z,w] = gauss_legendre(n)
k = 1:n-1;
beta = k./sqrt(4*k.^2-1);
[V,D] = eig(diag(beta,1) + diag(beta,-1));
[z,i] = sort(diag(D));
w = 2*(V(1,i).^2)';
end

function write_errors(filename,out)
fid = fopen(filename,'w');
assert(fid >= 0,'Cannot open output CSV.');
closer = onCleanup(@() fclose(fid));
fprintf(fid,['nu,updates,global_relative_L2,local_relative_L2,' ...
    'relative_sample_residual,finite_operator_bound\n']);
rows = [out.nu out.updateCount out.globalRelativeL2 out.localRelativeL2 ...
    out.relativeSampleResidual out.finiteOperatorBound];
fprintf(fid,'%d,%d,%.17g,%.17g,%.17g,%.17g\n',rows.');
end

function save_figure(f,folder,name)
drawnow;
file = fullfile(folder,name);
print(f,[file '.png'],'-dpng','-r300');
print(f,[file '.pdf'],'-dpdf','-painters');
end

function f1 = draw_surfaces(out)
[X,Y] = meshgrid(out.plotGrid);
f1 = figure('Color','w','Position',[60 80 1320 430], ...
    'PaperUnits','inches','PaperPosition',[0 0 9 3.2],'PaperSize',[9 3.2]);
for j = 1:numel(out.plotNu)
    E = abs(out.Ftrue - out.snapshots{j});
    top = max(E(:));
    subplot(1,numel(out.plotNu),j);
    surf(X,Y,E,'EdgeColor','none');
    xlabel('x'); ylabel('y'); zlabel('|f-f_\nu|');
    title(sprintf('\\nu=%d, E_R=%.3e',out.plotNu(j), ...
        out.localRelativeL2(out.plotNu(j)+1)),'FontWeight','normal');
    xlim([-2 2]); ylim([-2 2]); view(42,28); grid on; box on;
    if top > 0, zlim([0 1.05*top]); caxis([0 top]); end
    set(gca,'FontSize',14,'LineWidth',1);
    colorbar;
end
colormap(f1,hot(256));
end

function f2 = draw_convergence(out)
f2 = figure('Color','w','Position',[100 100 830 530], ...
    'PaperUnits','inches','PaperPosition',[0 0 6.2 4],'PaperSize',[6.2 4]);
semilogy(out.nu,out.globalRelativeL2,'-o','LineWidth',1.4); hold on;
semilogy(out.nu,out.localRelativeL2,'-s','LineWidth',1.4);
keep = out.finiteOperatorBound >= eps;
semilogy(out.nu(keep),out.finiteOperatorBound(keep),'--','LineWidth',1.4);
labels = {'Global L^2 error','Local L^2 error on [-2,2]^2', ...
    'Computed finite-operator bound'};
if out.finiteQEstimate < 1
    qBound = out.finiteQEstimate.^(out.nu+1);
    keep = qBound >= eps;
    semilogy(out.nu(keep),qBound(keep),':','LineWidth',1.5);
    labels{end+1} = 'Finite-window (q+eta) estimate';
end
xlabel('Iteration index \nu (first correction: \nu=0)');
ylabel('Relative L^2 error');
title(sprintf('Hermite/projection iteration: computed \\rho = %.4g',out.rho));
legend(labels,'Location','southwest'); grid on; box on;
set(gca,'FontSize',11); xlim([0 max(out.nu)]);
end
