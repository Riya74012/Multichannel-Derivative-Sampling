function out = figure7_hermite_projection(makePlots, saveOutputs)
%Simulation_2: Hermite Projection
if nargin < 1, makePlots = true; end
if nargin < 2, saveOutputs = true; end
%Parameters
N = 4;                         
X = 0.27*(-24:24);             
Y = 0.25+0.59*(-12:12);        
m = 1; n = 2; r = 1; s = 2;
tau = 0.5;
maxNu = 50;
plotNu = [1,5,10];
quadratureOrder = 16;           
plotGrid = linspace(-2,2,161);
commonZScale = false;           

assert(N >= 1 && N == floor(N), 'Use an integer N >= 1.');
assert(tau > 0 && tau <= 1, 'Use 0 < tau <= 1.');
assert(all(plotNu >= 0 & plotNu <= maxNu & plotNu == floor(plotNu)), ...
    'plotNu must contain integer update counts between 0 and maxNu.');
[pp,qq] = ndgrid(-N:N,-N:N);
p = pp(:); q = qq(:);
nb = numel(p);
u = p+q; v = p-q;
G = double(bsxfun(@eq,u,u.')).* exp(-pi/2*bsxfun(@minus,v,v.').^2)/(2*sqrt(2));
Rchol = chol(G);              

fprintf('Building the Figure 7 Hermite/projection operators...\n');
mx = build_axis(X,m,r,quadratureOrder);
my = build_axis(Y,n,s,quadratureOrder);
[B,W] = projection_maps(mx,my,p,q,true);
S = measurement_maps(X,Y,p,q);
A = zeros(nb);
for k=1:2
    for l=1:3, A = A+B{k,l}*S{k,l}; end
end
A = G\A;
rho = norm(Rchol*(eye(nb)-tau*A)/Rchol,2);
assert(rho < 1, 'The finite iteration is not contractive; revise the sampling window.');
mxFine = build_axis(X,m,r,quadratureOrder+8);
myFine = build_axis(Y,n,s,quadratureOrder+8);
[Bfine,~] = projection_maps(mxFine,myFine,p,q,false);
quadratureChange = 0;
for k=1:2
    for l=1:3
        quadratureChange = max(quadratureChange, ...
            norm(B{k,l}-Bfine{k,l},'fro')/max(norm(Bfine{k,l},'fro'),realmin));
    end
end
assert(quadratureChange < 1e-10, 'Projection quadrature has not stabilized. Increase quadratureOrder.');
clear mxFine myFine Bfine

data = target_samples(X,Y);
[history,sampleResidual,projectionCheck] = hermite_projection_iteration(data,S,mx,my,W,B,G,tau,maxNu);
assert(projectionCheck < 1e-10, 'Hermite projection consistency check failed.');

cReference = zeros(nb,1);
cReference(p==0 & q==0) = 1;
cReference(p==1 & q==-1) = 0.8;
cReference(p==-1 & q==1) = -0.6;
globalReference = norm(Rchol*cReference);
[XE,YE] = ndgrid(plotGrid,plotGrid);
Ftrue = generator_value(XE,YE)+0.8*generator_value(XE-1,YE+1)-0.6*generator_value(XE+1,YE-1);
Qplot = zeros(numel(XE),nb);
for b=1:nb
    temp = generator_value(XE-p(b),YE-q(b));
    Qplot(:,b) = temp(:);
end
w = trapezoidal_weights(plotGrid);
localWeights = w*w.';
localReferenceSquared = sum(sum(localWeights.*abs(Ftrue).^2));
nu = (0:maxNu).';
localError = zeros(maxNu+1,1);
globalError = zeros(maxNu+1,1);
snapshots = cell(1,numel(plotNu));
for j=1:numel(nu)
    c = history(:,j);
    F = reshape(Qplot*c,size(Ftrue));
    localError(j) = sqrt(sum(sum(localWeights.*abs(F-Ftrue).^2))/localReferenceSquared);
    globalError(j) = norm(Rchol*(c-cReference))/globalReference;
    hits = find(plotNu==nu(j));
    for h=hits, snapshots{h} = F; end
end
finiteOperatorBound = rho.^nu; 
assert(all(globalError <= finiteOperatorBound+1e-11), ...
    'Computed global errors violate the finite contraction bound.');
out.generator = 'sinc(x+y)*exp(-pi*(x-y)^2)';
out.model = 'A_NR=P_N*1_R*H with the exact global continuous L2 Gram matrix';
out.initialization = 'f_0=0; nu is the number of corrections';
out.localNorm = 'Trapezoidal approximation to L2([-2,2]^2)';
out.N=N; out.p=p; out.q=q; out.X=X; out.Y=Y;
out.m=m; out.n=n; out.r=r; out.s=s;
out.tau=tau; out.nu=nu; out.updateCount=nu; out.plotNu=plotNu;
out.quadratureOrder=quadratureOrder;
out.quadratureChange=quadratureChange;
out.hermiteConstraintResidual=max(mx.hermiteCheck,my.hermiteCheck);
out.projectionCheck=projectionCheck;
out.rho=rho; out.finiteOperatorBound=finiteOperatorBound;
out.localRelativeL2=localError; out.globalRelativeL2=globalError;
out.relativeSampleResidual=sampleResidual;
out.coefficientHistory=history; out.Gram=G; out.finiteOperator=A;
out.plotGrid=plotGrid; out.Ftrue=Ftrue; out.snapshots=snapshots;

fprintf('\nFigure 7: sinc-Gaussian generator; explicit Hermite -> L2 projection\n');
fprintf('Unknown coefficients: %d; sample nodes: %d x %d; channels: 6\n', nb,numel(X),numel(Y));
fprintf('Sampling rectangle: [%.4f,%.4f] x [%.4f,%.4f]\n', X(1),X(end),Y(1),Y(end));
fprintf('Initialization: f_0=0; relaxation tau=%.3f; nu=update count\n',tau);
fprintf('Hermite cardinal-condition residual: %.3e\n',out.hermiteConstraintResidual);
fprintf('Projection quadrature relative change: %.3e\n',quadratureChange);
fprintf('Explicit-Hermite projection consistency: %.3e\n',projectionCheck);
fprintf('Computed finite-operator L2 contraction norm: %.12g\n',rho);
fprintf('This is a numerical finite-model norm, not the infinite-model q.\n');
fprintf('\n nu      local relative L2     global relative L2     sample residual\n');
rows = unique([0,1,plotNu]);
for j=rows
    fprintf('%3d       %.10e          %.10e          %.10e\n', ...
        j,localError(j+1),globalError(j+1),sampleResidual(j+1));
end
fprintf('\nUse the printed LOCAL errors in the Figure 7 caption.\n');
fprintf('Errors near machine precision depend on floating-point rounding.\n');

outputFolder = fullfile(fileparts(mfilename('fullpath')),'figure7_results');
if saveOutputs
    if ~exist(outputFolder,'dir'), mkdir(outputFolder); end
    out.outputFolder = outputFolder;
    write_errors(fullfile(outputFolder,'figure7_errors.csv'),out);
    save(fullfile(outputFolder,'figure7_results.mat'),'out');
end
if makePlots
    fSurfaces = draw_figures(out,commonZScale);
    if saveOutputs
        print(fSurfaces,fullfile(outputFolder,'figure7_pointwise_errors.png'),'-dpng','-r300');
        print(fSurfaces,fullfile(outputFolder,'figure7_pointwise_errors.pdf'),'-dpdf','-vector');
   end
end
if saveOutputs, fprintf('Output folder: %s\n',outputFolder); end
end

function a = build_axis(nodes,m,r,nq)
nodes=nodes(:);
assert(all(diff(nodes)>0),'Nodes must be strictly increasing.');
assert(mod(numel(nodes)-1,m)==0,'Use a whole number of Hermite blocks.');
degree=(m+1)*(r+1)-1;
nblocks=(numel(nodes)-1)/m;
[z,w]=gauss_legendre(nq); t=(z+1)/2; w=w/2;
qnodes=zeros(nblocks*nq,1); weights=zeros(nblocks*nq,1);
H=cell(1,r+1);
for k=0:r, H{k+1}=spalloc(nblocks*nq,numel(nodes),nblocks*nq*(m+1)); end
check=0;
for b=1:nblocks
    ids=1+(b-1)*m+(0:m);
    h=nodes(ids(end))-nodes(ids(1));
    u=(nodes(ids)-nodes(ids(1)))/h;
    V=zeros(degree+1);
    for aNode=1:m+1
        for k=0:r
            row=(aNode-1)*(r+1)+k+1;
            for power=k:degree
                V(row,power+1)=factorial(power)/factorial(power-k)*u(aNode)^(power-k);
            end
        end
    end
    scales=repmat(h.^(0:r),1,m+1);
    coeff=V\diag(scales);
    cardinal=bsxfun(@rdivide,V*coeff,scales(:));
    check=max(check,norm(cardinal-eye(degree+1),inf));
    values=bsxfun(@power,t,0:degree)*coeff;
    rows=(b-1)*nq+(1:nq);
    for k=0:r, H{k+1}(rows,ids)=values(:,k+1:r+1:end); end
    qnodes(rows)=nodes(ids(1))+h*t;
    weights(rows)=h*w;
end
assert(check<1e-8,'Hermite cardinal conditions failed.');
a.H=H; a.qnodes=qnodes; a.weights=weights; a.hermiteCheck=check;
end

function [B,W] = projection_maps(mx,my,p,q,keepW)
nx=size(mx.H{1},2); ny=size(my.H{1},2); nb=numel(p);
B=cell(2,3);
for k=1:2
    for l=1:3, B{k,l}=zeros(nb,nx*ny); end
end
W=[];
if keepW, W=zeros(nb,numel(mx.qnodes)*numel(my.qnodes)); end
[XQ,YQ]=ndgrid(mx.qnodes,my.qnodes);
weights=mx.weights*my.weights.';
for b=1:nb
    weighted=weights.*generator_value(XQ-p(b),YQ-q(b));
    if keepW, W(b,:)=weighted(:).'; end
    for k=1:2
        left=mx.H{k}.'*weighted;
        for l=1:3
            temp=left*my.H{l};
            B{k,l}(b,:)=temp(:).';
        end
    end
end
end

function S = measurement_maps(X,Y,p,q)
[XS,YS]=ndgrid(X,Y); nb=numel(p);
S=cell(2,3);
for k=1:2
    for l=1:3, S{k,l}=zeros(numel(XS),nb); end
end
for b=1:nb
    J=generator_jet(XS-p(b),YS-q(b));
    for k=1:2
        for l=1:3, temp=J{k,l}; S{k,l}(:,b)=temp(:); end
    end
end
end

function data = target_samples(X,Y)
[XS,YS]=ndgrid(X,Y);
data=cell(2,3);
for k=1:2
    for l=1:3, data{k,l}=zeros(size(XS)); end
end
terms=[1,0,0; 0.8,1,-1; -0.6,-1,1];
for b=1:size(terms,1)
    J=generator_jet(XS-terms(b,2),YS-terms(b,3));
    for k=1:2
        for l=1:3, data{k,l}=data{k,l}+terms(b,1)*J{k,l}; end
    end
end
end

function [history,sampleResidual,check] = hermite_projection_iteration( ...
    data,S,mx,my,W,B,G,tau,maxNu)
% The true coefficients and the true continuous signal are not inputs.
c=zeros(size(G,1),1);
history=zeros(numel(c),maxNu+1); % column nu+1 contains c_nu; c_0=0
sampleResidual=zeros(maxNu+1,1);
sampleResidual(1)=1;
dataSquared=0;
for k=1:2
    for l=1:3, dataSquared=dataSquared+sum(abs(data{k,l}(:)).^2); end
end
check=0;
for nu=1:maxNu
    Hres=zeros(numel(mx.qnodes),numel(my.qnodes));
    rhsMap=zeros(size(c));
    for k=1:2
        for l=1:3
            residual=data{k,l}-reshape(S{k,l}*c,size(data{k,l}));
            Hres=Hres+mx.H{k}*residual*my.H{l}.';
            rhsMap=rhsMap+B{k,l}*residual(:); 
        end
    end
    rhs=W*Hres(:);             
    dc=G\rhs;                 
    check=max(check,norm(rhs-rhsMap)/max(norm(rhsMap),1e-24));
    c=c+tau*dc;
    history(:,nu+1)=c;
    residualSquared=0;
    for k=1:2
        for l=1:3
            temp=data{k,l}(:)-S{k,l}*c;
            residualSquared=residualSquared+sum(abs(temp).^2);
        end
    end
    sampleResidual(nu+1)=sqrt(residualSquared/dataSquared);
end
end

function value = generator_value(x,y)
value=sinc_derivative(x+y,0).*exp(-pi*(x-y).^2);
end

function J = generator_jet(x,y)
% D_x=partial_u+partial_v, D_y=partial_u-partial_v, u=x+y, v=x-y.
u=x+y; v=x-y;
S0=sinc_derivative(u,0); S1=sinc_derivative(u,1);
S2=sinc_derivative(u,2); S3=sinc_derivative(u,3);
E0=exp(-pi*v.^2);
E1=(-2*pi*v).*E0;
E2=(4*pi^2*v.^2-2*pi).*E0;
E3=(12*pi^2*v-8*pi^3*v.^3).*E0;
J=cell(2,3);
J{1,1}=S0.*E0;
J{1,2}=S1.*E0-S0.*E1;
J{1,3}=S2.*E0-2*S1.*E1+S0.*E2;
J{2,1}=S1.*E0+S0.*E1;
J{2,2}=S2.*E0-S0.*E2;
J{2,3}=S3.*E0-S2.*E1-S1.*E2+S0.*E3;
end

function value = sinc_derivative(u,k)
z=pi*u; value=zeros(size(z)); near=abs(z)<=1;
t=z(near); temp=zeros(size(t));
for a=ceil(k/2):16
    temp=temp+(-1)^a/((2*a+1)*factorial(2*a-k))*t.^(2*a-k);
end
value(near)=pi^k*temp;
t=z(~near); si=sin(t); co=cos(t);
switch k
    case 0, temp=si./t;
    case 1, temp=pi*(co./t-si./t.^2);
    case 2, temp=pi^2*(-si./t-2*co./t.^2+2*si./t.^3);
    case 3, temp=pi^3*(-co./t+3*si./t.^2+6*co./t.^3-6*si./t.^4);
    otherwise, error('Only sinc derivative orders 0,1,2,3 are implemented.');
end
value(~near)=temp;
end

function [z,w] = gauss_legendre(n)
k=(1:n-1).'; b=k./sqrt(4*k.^2-1);
[V,D]=eig(diag(b,1)+diag(b,-1));
[z,order]=sort(diag(D));
w=2*(V(1,order).').^2;
end

function w = trapezoidal_weights(x)
x=x(:); dx=diff(x); w=zeros(size(x));
w(1)=dx(1)/2; w(end)=dx(end)/2;
w(2:end-1)=(dx(1:end-1)+dx(2:end))/2;
end

function write_errors(path,out)
fid=fopen(path,'w'); assert(fid~=-1,'Could not open the error CSV.');
cleanup=onCleanup(@() fclose(fid));
fprintf(fid,'nu,updates,local_relative_L2,global_relative_L2,relative_sample_residual,finite_operator_bound\n');
for j=1:numel(out.nu)
    fprintf(fid,'%d,%d,%.17g,%.17g,%.17g,%.17g\n', ...
        out.nu(j),out.updateCount(j),out.localRelativeL2(j), ...
        out.globalRelativeL2(j),out.relativeSampleResidual(j),out.finiteOperatorBound(j));
end
end

function [fSurfaces,fConvergence] = draw_figures(out,commonZScale)
fSurfaces=figure('Color','w','Position',[70,160,1350,430]);
set(fSurfaces,'PaperPositionMode','auto');
n=numel(out.plotNu); top=0;
for j=1:n
    E=abs(out.Ftrue-out.snapshots{j});
    top=max(top,max(E(:)));
end
for j=1:n
    ax=subplot(1,n,j,'Parent',fSurfaces);
    E=abs(out.Ftrue-out.snapshots{j});
    % Stored arrays use ndgrid (x along rows); surf requires this transpose.
    surf(ax,out.plotGrid,out.plotGrid,E.','EdgeColor','none');
    colormap(ax,hot(256)); view(ax,[-45,30]); grid(ax,'on'); box(ax,'on');
    xlabel(ax,'x'); ylabel(ax,'y'); zlabel(ax,'|f-f_\nu|','Interpreter','tex');
    title(ax,{sprintf('(%c) \\nu = %d',char(96+j),out.plotNu(j)), ...
        sprintf('Local relative error = %.4e',out.localRelativeL2(out.plotNu(j)+1))}, ...
        'Interpreter','tex','FontWeight','normal','FontSize',10);
    xlim(ax,[-2,2]); ylim(ax,[-2,2]);
    if commonZScale, upper=top; else, upper=max(E(:)); end
    if upper==0, upper=eps; end
    zlim(ax,[0,1.05*upper]);
    caxis(ax,[0,upper]);
    set(ax,'FontSize',10,'LineWidth',0.8);
end
end
