clc;
clear;
close all;
%Example 3.1: Gaussian 2D
N = 64;
w1 = linspace(-2,2,N);
w2 = linspace(-2,2,N);
[W1,W2] = meshgrid(w1,w2);
M1 = 2;
M2 = 1;
M = M1*M2;
x11 = 1/4;
x12 = 1/3;
x22 = 2/3;
K1 = 20;
K2 = 20;
k1Range = -K1:K1;
k2Range = -K2:K2;
x = linspace(-2, 2, N);
[X, Y] = meshgrid(x, x);
phi = @(x,y) exp(-pi*(x.^2+y.^2));
dphi_dx = @(x,y) -2*pi*x.*exp(-pi*(x.^2+y.^2));
f = @(x,y) phi(x-1,y+1)+phi(x+1,y-1);
dfdx = @(x,y) dphi_dx(x-1,y+1)+dphi_dx(x+1,y-1);
phiHat = @(u,v) exp(-pi*(u.^2+v.^2));

fHat = @(u,v) phiHat(u,v).*(exp(-2*pi*1i*(u-v)) + exp( 2*pi*1i*(u-v)));
lset = [0 0;
        1 0];
numPoly = size(lset,1);

H{1} = @(u,v) exp(2*pi*1i*(x11*u+x12*v));

H{2} = @(u,v) (2*pi*1i*u).*exp(2*pi*1i*(x11*u+x12*v));

H{3} = @(u,v) exp(2*pi*1i*(x11*u+x22*v));

H{4} = @(u,v) (2*pi*1i*u).*exp(2*pi*1i*(x11*u+x22*v));
numChannels = 4;
fprintf('Building polyphase matrix...\n');

Phi = zeros(N,N,numChannels,numPoly);

for i=1:N

    for j=1:N

        omega1 = W1(i,j);
        omega2 = W2(i,j);

        for m=1:numChannels

            for l=1:numPoly

                l1 = lset(l,1);
                l2 = lset(l,2);
                S = 0;
                for k1=k1Range
                    for k2=k2Range
                        xi  = omega1-k1/M1;
                        eta = omega2-k2/M2;
                        phase = exp(2*pi*1i*((k1/M1)*l1 + (k2/M2)*l2 ));
                        S = S + H{m}(xi,eta).*phase.*phiHat(xi,eta);
                    end
                end
                Phi(i,j,m,l)=S/M;
            end
        end
    end
end
rankMap = zeros(N,N);
condMap = zeros(N,N);
sigmaMin = zeros(N,N);
for i=1:N
    for j=1:N
        A = squeeze(Phi(i,j,:,:));
        s = svd(A);
        rankMap(i,j)=rank(A);
        sigmaMin(i,j)=s(end);

        condMap(i,j)=s(1)/max(s(end),eps);
    end
end
fprintf('Minimum rank = %d\n',min(rankMap(:)));
fprintf('Maximum rank = %d\n',max(rankMap(:)));
N1 = 20;
N2 = 20;
n1 = -N1:N1;
n2 = -N2:N2;
[N1grid,N2grid]=meshgrid(n1,n2);
Ysample{1}=f(1/4+2*N1grid,1/3+N2grid);
Ysample{2}=dfdx(1/4+2*N1grid,1/3+N2grid);
Ysample{3}=f(1/4+2*N1grid,2/3+N2grid);
Ysample{4}=dfdx(1/4+2*N1grid,2/3+N2grid);
fprintf('Sample sequences computed.\n');
fprintf('Computing sampled spectra...\n');
Yspec=zeros(N,N,numChannels);
for m=1:numChannels
    sample=Ysample{m};
    for i=1:N
        for j=1:N
            omega1=W1(i,j);
            omega2=W2(i,j);
            S=0;
            for a=1:length(n1)
                for b=1:length(n2)
                    phase=exp(-2*pi*1i*( ...
                        2*n1(a)*omega1 + ...
                        n2(b)*omega2));
                    S=S+sample(b,a).*phase;
                end
            end
            Yspec(i,j,m)=S;
        end
    end
end
fprintf('Sample spectra finished.\n');
fprintf('\nRecovering polyphase components...\n');
Ctilde = zeros(N,N,numPoly);
Residual = zeros(N,N);
Condition = zeros(N,N);
SigmaMin = zeros(N,N);
SigmaMax = zeros(N,N);
for i = 1:N
    for j = 1:N
        A = squeeze(Phi(i,j,:,:));
        b = squeeze(Yspec(i,j,:));
        s = svd(A);
        SigmaMax(i,j) = s(1);
        SigmaMin(i,j) = s(end);
        Condition(i,j) = s(1)/max(s(end),eps);
        Apinv = pinv(A);
        c = Apinv*b;
        Ctilde(i,j,:) = c;
        Residual(i,j) = norm(A*c-b);
    end
end
fprintf('Maximum residual        = %.3e\n',max(Residual(:)));
fprintf('Average residual        = %.3e\n',mean(Residual(:)));
fprintf('Maximum condition no.   = %.3e\n',max(Condition(:)));
fprintf('Minimum condition no.   = %.3e\n',min(Condition(:)));
fprintf('Minimum singular value  = %.3e\n',min(SigmaMin(:)));
fprintf('Maximum singular value  = %.3e\n',max(SigmaMax(:)));
figure;
fprintf('\nRecovering polyphase coefficients...\n');
Ctilde = zeros(N,N,numPoly);
Residual = zeros(N,N);
Condition = zeros(N,N);
for i = 1:N
    for j = 1:N
        % 4 x 2 polyphase matrix
        A = squeeze(Phi(i,j,:,:));
        % 4 x 1 sampled spectrum
        b = squeeze(Yspec(i,j,:));
        s = svd(A);
        Condition(i,j) = s(1)/max(s(end),eps);
        Apinv = pinv(A);
        c = Apinv*b;
        Ctilde(i,j,:) = c;
        % residual
        Residual(i,j) = norm(A*c-b);
    end
end
fprintf('Maximum residual        = %.3e\n',max(Residual(:)));
fprintf('Average residual        = %.3e\n',mean(Residual(:)));
fprintf('Maximum condition no.   = %.3e\n',max(Condition(:)));
fprintf('Minimum condition no.   = %.3e\n',min(Condition(:)));
fprintf('\nConstructing reconstructed Fourier transform...\n');
Fhat_rec = zeros(N,N);
for i = 1:N
    for j = 1:N
        omega1 = W1(i,j);
        c0 = Ctilde(i,j,1);
        c1 = Ctilde(i,j,2);
        D = c0 + c1;
        Fhat_rec(i,j) = phiHat(omega1,W2(i,j)).*D;
    end
end

Fhat_exact = fHat(W1,W2);
f_rec = zeros(N, N);
W1_vec = W1(:);
W2_vec = W2(:);
Fhat_vec = fHat(W1,W2); 

fprintf('Computing Inverse Fourier Transform...\n');
dw = w1(2) - w1(1); 
Fhat_rec_vec = Fhat_rec(:); 

for px = 1:N
    x_row = X(px, :); % 1 x N vector
    y_row = Y(px, :); % 1 x N vector
    exponent = exp(2*pi*1i*(W1_vec * x_row + W2_vec * y_row)); 
    f_rec(px, :) = (Fhat_rec_vec.' * exponent) * (dw^2); 
end

f_rec = real(f_rec);
F_true = f(X, Y);

figure

subplot(1,3,1); 
surf(X, Y, F_true); 
shading interp; 
title('(a)'); 
ax = gca;
ax.FontSize = 14;          
ax.LineWidth = 1.0;
axis tight;

subplot(1,3,2); 
surf(X, Y, f_rec); 
shading interp; 
title('(b)'); 
ax = gca;
ax.FontSize = 14;          
ax.LineWidth = 1.0;
axis tight;

subplot(1,3,3); 
surf(X, Y, abs(f_rec-F_true)); 
shading interp; 
title('(c)'); 
ax = gca;
ax.FontSize = 14;          
ax.LineWidth = 1.0;
axis tight;
view(38,28);
err = norm(F_true(:) - f_rec(:)) / norm(F_true(:));
fprintf('Relative error = %.6e\n', err);

