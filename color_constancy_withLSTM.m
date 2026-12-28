function[R,L,N]=color_constancy_withLSTM(S,params)
% Notation: S = input, S_ewagf = EWAGF output, R = reflectance, L = illumination, N = noise.
% Returned R and L are the final estimates R* and L* (Eq. 18); channels use _ch1, _ch2, _ch3.
% Parameter fields follow the interface in main.m.
%% Parameters and initialization
    sigma3=params.ro;
    mu=params.u;
    reg_R_extra=0;
    alpha=params.beta;
    beta=params.omega;
    delta=params.delta;
    sigma1=params.lambda;
    reg_diag_R=0;
    reg_diag_L=0;
    grad_threshold=params.epsilon;
    sigma2 = 10; % Original Eq. 9 denominator; named without changing its value.
    % Paper notation (Eqs. 7-17): alpha = TV weight; beta = structural-gradient weight;
    % sigma1 and sigma2 are the original gradient-amplification coefficients;
    % mu = ADM penalty, sigma3 = its growth factor, delta = noise weight.
    % grad_threshold is a distinct implementation threshold, NOT the diffusion epsilon.
    % reg_R_extra and reg_diag_R/L are original zero-valued implementation terms, not paper parameters.

    max_adm_iters=30;

    L_ch1=S(:,:,1)*0.299+S(:,:,2)*0.587+S(:,:,3)*0.114;
    L_ch2=L_ch1;
    L_ch3=L_ch1;

    S_ch1=S(:,:,1);
    S_ch2=S(:,:,2);
    S_ch3=S(:,:,3);

    R=S;
    L=S;

    contrast = std2(S);
    brightness = mean(S(:));
    detail = std2(gradient(S));
    m_1 = contrast;
    m_2 = brightness;
    m_3 = detail;
    e_1 = -m_1 * log(m_1) - (1 - m_1) * log(1 - m_1);
    e_2 = -m_2 * log(m_2) - (1 - m_2) * log(1 - m_2);
    e_3 = -m_3 * log(m_3) - (1 - m_3) * log(1 - m_3);
    e_sum = e_1 + e_2 + e_3;
    w_e_1 = (1 - e_1) / (3 - e_sum);
    w_e_2 = (1 - e_2) / (3 - e_sum);
    w_e_3 = (1 - e_3) / (3 - e_sum);
    w_e = w_e_1*m_1+ w_e_2*m_2 + w_e_3*m_3;
    f_S_ch1 = guidedfilter(S_ch1,S_ch1,16,1e-3);
    f_S_ch2 = guidedfilter(S_ch2,S_ch2,16,1e-3);
    f_S_ch3 = guidedfilter(S_ch3,S_ch3,16,1e-3);
    f_S = cat(3,f_S_ch1,f_S_ch2,f_S_ch3);
    S_ewagf = (R - f_S) * (1+w_e) + f_S;
    R = S_ewagf;
    % S_ewagf is the preprocessed scene (paper S with caron, Eq. 4).
    clear f_S_ch1 f_S_ch2 f_S_ch3 f_S
%% Sparse gradient operator
    % Image dimensions: H rows and W columns.
    [H,W,~]=size(S);
    zero_pad_width=zeros(W,H*W);
    zero_pad_height=zeros(H,H*W);
    row_neg=1:H*W;
    row_neg(mod(row_neg,H)==1)=[];
    row_pos=row_neg+1;
    col_neg=1:H*W;
    col_neg(mod(col_neg,H)==0)=[];
    row_pos=row_neg;
    col_pos=row_pos;
    horizontal_edge_indices=1:(W-1)*H;
    col_neg=[col_neg,horizontal_edge_indices];
    row_neg=[row_neg,H*W+1:H*W+(W-1)*H];
    row_pos=[row_pos,H*W+1:H*W+(W-1)*H];
    horizontal_neighbor_indices=1:(W-1)*H;
    horizontal_neighbor_indices=horizontal_neighbor_indices+H;
    col_pos=[col_pos,horizontal_neighbor_indices];

    Nabla_neg=sparse(row_neg,col_neg,-1,H*W+(W-1)*H,H*W);
    Nabla_pos=sparse(row_pos,col_pos,1,H*W+(W-1)*H,H*W);
    Nabla=Nabla_neg+Nabla_pos;
    Nabla_padded=[Nabla(1:H*W,:);zero_pad_height;Nabla(H*W+1:end,:)];
    Nabla=Nabla_padded;
%%
    S_ewagf_ch1 = R(:,:,1);
    grad_S_ewagf_target_ch1=Nabla*S_ewagf_ch1(:);
    grad_y=grad_S_ewagf_target_ch1(1:H*W);
    grad_y=reshape(grad_y,H,W);
    grad_x=grad_S_ewagf_target_ch1(1+H*W:end);
    grad_x=reshape(grad_x,H,W);
    grad_S_ewagf_target_ch1=[grad_y;grad_x];
    S_ewagf_ch2 = R(:,:,2);
    grad_S_ewagf_target_ch2=Nabla*S_ewagf_ch2(:);
    grad_y=grad_S_ewagf_target_ch2(1:H*W);
    grad_y=reshape(grad_y,H,W);
    grad_x=grad_S_ewagf_target_ch2(1+H*W:end);
    grad_x=reshape(grad_x,H,W);
    grad_S_ewagf_target_ch2=[grad_y;grad_x];
    S_ewagf_ch3 = R(:,:,3);
    grad_S_ewagf_target_ch3=Nabla*S_ewagf_ch3(:);
    grad_y=grad_S_ewagf_target_ch3(1:H*W);
    grad_y=reshape(grad_y,H,W);
    grad_x=grad_S_ewagf_target_ch3(1+H*W:end);
    grad_x=reshape(grad_x,H,W);
    grad_S_ewagf_target_ch3=[grad_y;grad_x];
    grad_S_ewagf_raw_ch1=grad_S_ewagf_target_ch1;
    grad_S_ewagf_raw_ch2=grad_S_ewagf_target_ch2;
    grad_S_ewagf_raw_ch3=grad_S_ewagf_target_ch3;
    grad_S_ewagf_target_ch1(abs(grad_S_ewagf_target_ch1)<grad_threshold)=0;
    grad_S_ewagf_target_ch2(abs(grad_S_ewagf_target_ch2)<grad_threshold)=0;
    grad_S_ewagf_target_ch3(abs(grad_S_ewagf_target_ch3)<grad_threshold)=0;

    N=zeros(size(S));
    N_ch1=N(:,:,1);
    N_ch2=N(:,:,2);
    N_ch3=N(:,:,3);
    grad_S_ewagf_target_ch1=(1+sigma1*exp(-abs(grad_S_ewagf_target_ch1)/sigma2)).*grad_S_ewagf_target_ch1;
    grad_S_ewagf_target_ch2=(1+sigma1*exp(-abs(grad_S_ewagf_target_ch2)/sigma2)).*grad_S_ewagf_target_ch2;
    grad_S_ewagf_target_ch3=(1+sigma1*exp(-abs(grad_S_ewagf_target_ch3)/sigma2)).*grad_S_ewagf_target_ch3;
    % grad_S_ewagf_target_ch* is the amplified reference gradient rho .* nabla(S_ewagf),
    % not the residual G = nabla(R) - rho .* nabla(S_ewagf) itself (Eqs. 8-9).

    vartheta_ch1=zeros(2*H,W);
    vartheta_ch2=zeros(2*H,W);
    vartheta_ch3=zeros(2*H,W);
    D_adm_ch1=zeros(2*H,W);
    D_adm_ch2=zeros(2*H,W);
    D_adm_ch3=zeros(2*H,W);
    % vartheta_ch* are Lagrange multipliers; D_adm_ch* are the shrinkage auxiliaries (Eqs. 13-17).
    % D_diff below denotes the forward-diffused illumination (Eq. 12), distinct from D_adm.

    R_prev=S;
    L_prev=L;
    NablaT_Nabla=Nabla'*Nabla;

%% Alternating direction optimization
    rd_executed = false;
    for k=1:max_adm_iters

        grad_target_y=grad_S_ewagf_target_ch1(1:H,:);
        grad_target_x=grad_S_ewagf_target_ch1(1+H:end,:);
        NablaT_grad_target=reshape(Nabla'*[grad_target_y(:);grad_target_x(:)],H,W);
        diagL=sparse(1:H*W,1:H*W,L_ch1(:),H*W,H*W);
        rhs=2*reshape(diagL*(S_ewagf_ch1(:)-N_ch1(:)),H,W)+2*beta*NablaT_grad_target;
        A_system=2*diagL.*diagL+2*reg_R_extra*NablaT_Nabla+2*beta*NablaT_Nabla+sparse(1:H*W,1:H*W,reg_diag_R,H*W,H*W);
        R_ch1=A_system\rhs(:);
        R_ch1=reshape(R_ch1,H,W);
        R_ch1=max(0,R_ch1);

        grad_target_y=grad_S_ewagf_target_ch2(1:H,:);
        grad_target_x=grad_S_ewagf_target_ch2(1+H:end,:);
        NablaT_grad_target=reshape(Nabla'*[grad_target_y(:);grad_target_x(:)],H,W);
        diagL=sparse(1:H*W,1:H*W,L_ch2(:),H*W,H*W);
        rhs=2*reshape(diagL*(S_ewagf_ch2(:)-N_ch2(:)),H,W)+2*beta*NablaT_grad_target;
        A_system=2*diagL.*diagL+2*reg_R_extra*NablaT_Nabla+2*beta*NablaT_Nabla+sparse(1:H*W,1:H*W,reg_diag_R,H*W,H*W);
        R_ch2=A_system\rhs(:);
        R_ch2=reshape(R_ch2,H,W);
        R_ch2=max(0,R_ch2);

        grad_target_y=grad_S_ewagf_target_ch3(1:H,:);
        grad_target_x=grad_S_ewagf_target_ch3(1+H:end,:);
        NablaT_grad_target=reshape(Nabla'*[grad_target_y(:);grad_target_x(:)],H,W);
        diagL=sparse(1:H*W,1:H*W,L_ch3(:),H*W,H*W);
        rhs=2*reshape(diagL*(S_ewagf_ch3(:)-N_ch3(:)),H,W)+2*beta*NablaT_grad_target;
        A_system=2*diagL.*diagL+2*reg_R_extra*NablaT_Nabla+2*beta*NablaT_Nabla+sparse(1:H*W,1:H*W,reg_diag_R,H*W,H*W);

        R_ch3=A_system\rhs(:);
        R_ch3=reshape(R_ch3,H,W);
        R_ch3=max(0,R_ch3);

        vartheta_y=vartheta_ch1(1:H,:);
        vartheta_x=vartheta_ch1(1+H:end,:);
        NablaT_vartheta=reshape(Nabla'*[vartheta_y(:);vartheta_x(:)],H,W);
        D_adm_y=D_adm_ch1(1:H,:);
        D_adm_x=D_adm_ch1(1+H:end,:);
        NablaT_D_adm=reshape(Nabla'*[D_adm_y(:);D_adm_x(:)],H,W);
        diagR=sparse(1:H*W,1:H*W,R_ch1(:),H*W,H*W);
        rhs=2*reshape(diagR*(S_ewagf_ch1(:)-N_ch1(:)),H,W)-NablaT_vartheta+mu*NablaT_D_adm;
        A_system=2*diagR.*diagR+mu*NablaT_Nabla+sparse(1:H*W,1:H*W,reg_diag_L,H*W,H*W);
        L_ch1=A_system\rhs(:);
        L_ch1=reshape(L_ch1,H,W);
        L_ch1=max(0,L_ch1);

        vartheta_y=vartheta_ch2(1:H,:);
        vartheta_x=vartheta_ch2(1+H:end,:);
        NablaT_vartheta=reshape(Nabla'*[vartheta_y(:);vartheta_x(:)],H,W);
        D_adm_y=D_adm_ch2(1:H,:);
        D_adm_x=D_adm_ch2(1+H:end,:);
        NablaT_D_adm=reshape(Nabla'*[D_adm_y(:);D_adm_x(:)],H,W);
        diagR=sparse(1:H*W,1:H*W,R_ch2(:),H*W,H*W);
        rhs=2*reshape(diagR*(S_ewagf_ch2(:)-N_ch2(:)),H,W)-NablaT_vartheta+mu*NablaT_D_adm;
        A_system=2*diagR.*diagR+mu*NablaT_Nabla+sparse(1:H*W,1:H*W,reg_diag_L,H*W,H*W);
        L_ch2=A_system\rhs(:);
        L_ch2=reshape(L_ch2,H,W);
        L_ch2=max(0,L_ch2);

        vartheta_y=vartheta_ch3(1:H,:);
        vartheta_x=vartheta_ch3(1+H:end,:);
        NablaT_vartheta=reshape(Nabla'*[vartheta_y(:);vartheta_x(:)],H,W);
        D_adm_y=D_adm_ch3(1:H,:);
        D_adm_x=D_adm_ch3(1+H:end,:);
        NablaT_D_adm=reshape(Nabla'*[D_adm_y(:);D_adm_x(:)],H,W);
        diagR=sparse(1:H*W,1:H*W,R_ch3(:),H*W,H*W);
        rhs=2*reshape(diagR*(S_ewagf_ch3(:)-N_ch3(:)),H,W)-NablaT_vartheta+mu*NablaT_D_adm;
        A_system=2*diagR.*diagR+mu*NablaT_Nabla+sparse(1:H*W,1:H*W,reg_diag_L,H*W,H*W);
        L_ch3=A_system\rhs(:);
        L_ch3=reshape(L_ch3,H,W);
        L_ch3=max(0,L_ch3);
        L = cat(3,L_ch1,L_ch2,L_ch3);

        %% Reverse diffusion refinement
        if ~rd_executed
            num_diffusion_steps = 20;
            lambda = 0.1;
            epsilon = 15; % Original Eq. 10 contrast factor.
            [D_diff,net] = mydiff_to_LSTM(L, num_diffusion_steps, lambda, epsilon);
            L_net = double(predict(net,L(:)));
            L_net = reshape(L_net, [H, W, 3]);
            % L_net denotes the reverse-diffusion prediction (Eq. 21).
            L_ch1 = L_net(:,:,1);
            L_ch2 = L_net(:,:,2);
            L_ch3 = L_net(:,:,3);
            L = D_diff;
            % Retain the forward-diffused aggregate illumination for the convergence update.
            rd_executed = true;
        end

        R = cat(3,R_ch1,R_ch2,R_ch3);
        % Compute the spatial gradients of each illumination channel.
        grad_L_ch1=Nabla*L_ch1(:);
        % Separate the vertical and horizontal components.
        grad_y=grad_L_ch1(1:H*W);
        grad_y=reshape(grad_y,H,W);
        grad_x=grad_L_ch1(1+H*W:end);
        grad_x=reshape(grad_x,H,W);
        % Stack the two gradient components.
        grad_L_ch1=[grad_y;grad_x];

        grad_L_ch2=Nabla*L_ch2(:);
        grad_y=grad_L_ch2(1:H*W);
        grad_y=reshape(grad_y,H,W);
        grad_x=grad_L_ch2(1+H*W:end);
        grad_x=reshape(grad_x,H,W);
        grad_L_ch2=[grad_y;grad_x];

        grad_L_ch3=Nabla*L_ch3(:);
        grad_y=grad_L_ch3(1:H*W);
        grad_y=reshape(grad_y,H,W);
        grad_x=grad_L_ch3(1+H*W:end);
        grad_x=reshape(grad_x,H,W);
        grad_L_ch3=[grad_y;grad_x];

        % Total variation regularization via soft thresholding.
        % Update the shrinkage input.
        shrink_input=grad_L_ch1+vartheta_ch1/mu;
        % Update the auxiliary gradient.
        % Apply element-wise soft thresholding.
        D_adm_ch1=sign(shrink_input).*max(abs(shrink_input)-alpha/mu,0);
        shrink_input=grad_L_ch2+vartheta_ch2/mu;
        D_adm_ch2=sign(shrink_input).*max(abs(shrink_input)-alpha/mu,0);
        shrink_input=grad_L_ch3+vartheta_ch3/mu;
        D_adm_ch3=sign(shrink_input).*max(abs(shrink_input)-alpha/mu,0);

        N_ch1=(S_ewagf_ch1-R_ch1.*L_ch1)./(1+delta);
        N_ch2=(S_ewagf_ch2-R_ch2.*L_ch2)./(1+delta);
        N_ch3=(S_ewagf_ch3-R_ch3.*L_ch3)./(1+delta);

        N=cat(3,N_ch1,N_ch2,N_ch3);

        vartheta_ch1=vartheta_ch1+mu*(grad_L_ch1-D_adm_ch1);
        vartheta_ch2=vartheta_ch2+mu*(grad_L_ch2-D_adm_ch2);
        vartheta_ch3=vartheta_ch3+mu*(grad_L_ch3-D_adm_ch3);
        mu=mu*sigma3;

        diff_R=sum(sum(sum((R-R_prev).^2)))/sum(sum(sum((R_prev).^2)));
        diff_L=sum(sum(sum((L-L_prev).^2)))/sum(sum(sum((L_prev).^2)));

        R_prev=R;
        L_prev=L;

        disp(['diff_R: ',num2str(diff_R),char(9),char(9),'diff_L: ',num2str(diff_L)]);
        if diff_R<params.epsilon_stop_R&&diff_L<params.epsilon_stop_L

            break;
        end

    end
end
