clear; clc; close all;

% Example 3.5: phi(x,y) = sinc(x+y) exp(-pi(x-y)^2)
K = 20;
Ns = 22;
Nw = 64;
tol = 1e-6;
shift = [1/5 1/4];
ell = [0 0; 1 0; 0 1; 1 1];
channels = [0 0; 0 1; 1 0; 1 1];    % [x-derivative order, y-coset index]

phi  = @(x,y) mysinc(x+y).*exp(-pi*(x-y).^2);
phix = @(x,y) (dsinc(x+y) - 2*pi*(x-y).*mysinc(x+y)).*exp(-pi*(x-y).^2);
f  = @(x,y) phi(x-1,y-1) + phi(x-1,y);
fx = @(x,y) phix(x-1,y-1) + phix(x-1,y);

n = -Ns:Ns;
[N1,N2] = ndgrid(n);
E = exp(-2i*pi*n(:)*(0:Nw-1)/Nw);
g = {f, fx};
Yhat = zeros(4,Nw,Nw);
for r = 1:4
    m = channels(r,:);
    S = g{m(1)+1}(2*N1, shift(m(2)+1) + 2*N2);
    Yhat(r,:,:) = E.'*S*E;
end

%% Polyphase inversion
w = (0:Nw-1)/(2*Nw);
C = zeros(4,Nw,Nw);
smin = inf;
for p = 1:Nw
    for q = 1:Nw
        wpq = [w(p); w(q)];
        Phi = makePhi(wpq,K,shift,ell,channels);
        smin = min(smin, min(svd(Phi)));
        C(:,p,q) = exp(2i*pi*ell*wpq).*(pinv(Phi)*Yhat(:,p,q));
    end
end

%% Coefficient recovery and synthesis
x = linspace(-1,2.5,181);
[X,Y] = meshgrid(x);
nc = -Nw/2:Nw/2-1;
Frec = zeros(size(X));
count = 0;
for r = 1:4
    c = fftshift(ifft2(squeeze(C(r,:,:))));
    [a,b] = find(abs(c) > tol);
    for j = 1:numel(a)
        Frec = Frec + c(a(j),b(j)) * ...
            phi(X - 2*nc(a(j)) - ell(r,1), Y - 2*nc(b(j)) - ell(r,2));
    end
    count = count + numel(a);
end
Frec = real(Frec);

%% Error
F = f(X,Y);
AbsErr = abs(F - Frec);
relerr = norm(F(:) - Frec(:))/norm(F(:));

fprintf('Minimum sigma_min(Phi) = %.6e\n', smin);
fprintf('Minimum lambda_min(Phi^*Phi) = %.6e\n', smin^2);
fprintf('Number of retained coefficients = %d\n', count);
fprintf('Relative error = %.8f\n', relerr);
fprintf('Error in dB = %.4f dB\n', 20*log10(relerr));

%% Figure
data = {F, Frec, AbsErr};
labels = {'(a)', '(b)', '(c)'};
figure('Position',[100 100 1200 330]);
for j = 1:3
    subplot(1,3,j);
    surf(X,Y,data{j},'EdgeColor','none');
    title(labels{j});
    set(gca,'FontSize',14,'LineWidth',1);
    axis tight;
    view(38,28);
end

function Phi = makePhi(w,K,shift,ell,channels)
[k1,k2] = ndgrid(-K:K);
k = [k1(:) k2(:)].';
u = w - k/2;
keep = abs(sum(u,1)) <= 1;
k = k(:,keep);
u = u(:,keep);
phihat = 0.5*exp(-(pi/4)*(u(1,:) - u(2,:)).^2);
d = shift(channels(:,2)+1);
H = (2i*pi*u(1,:)).^channels(:,1) .* exp(2i*pi*d(:)*u(2,:));
Phi = (H.*phihat) * exp(1i*pi*ell*k).' / 4;
end

function y = mysinc(t)
y = ones(size(t));
i = abs(t) > 1e-10;
y(i) = sin(pi*t(i))./(pi*t(i));
end

function y = dsinc(t)
y = zeros(size(t));
i = abs(t) > 1e-7;
z = t(i);
y(i) = (pi*z.*cos(pi*z) - sin(pi*z))./(pi*z.^2);
end
