import torch
import torch.nn.init as torch_init
from .layers import *
import torch.nn as nn
# from configs_base2novel import build_config
import argparse
import clip

def weight_init(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        torch_init.xavier_uniform_(m.weight)
        # m.bias.data.fill_(0.1)


class TemporalModule(nn.Module):
    '''
    Temporal Module 
    return the v_feature
    '''
    def __init__(self, cfg,d_model,n_heads, dropout_rate, gamma, bias, device,norm=None):
        super(TemporalModule, self).__init__()
        self.n_heads = n_heads
        self.self_attn = GATMultiHeadLayer(512,512//self.n_heads,dropout=dropout_rate,alpha=cfg.alpha,nheads=self.n_heads,concat=True)
        # self.self_attn2 = GATMultiHeadLayer(512,512//self.n_heads,dropout=dropout_rate,alpha=0.2,nheads=self.n_heads,concat=True)
        self.linear2 = nn.Linear(512,512)
        #self.linear1 = nn.Conv1d(d_model, 512, kernel_size=1) #512,the same as t_input
        self.dropout = nn.Dropout(dropout_rate)
        self.norm = nn.LayerNorm(d_model)
        #self.norm = RMSNorm(d_model)
        self.device = device
        self.loc_adj = DistanceAdj(gamma, bias,self.device)
        # self.alpha = nn.Parameter(torch.tensor(0.))
        self.mask_rate = cfg.mask_rate
    def forward(self, x, seq_len=None):
        adj = self.loc_adj(x.shape[0], x.shape[1])#disadj:two version
        #simadj = self.adj(x, seq_len) #simadj 
         # mask the adj
        feats = x
        #print(feats.shape)
        feat_magnitudes = torch.norm(feats, p=2, dim=2)
        #print(feat_magnitudes.shape)
        k = int(self.mask_rate*feats.shape[1])# 0.4 
        topk = feat_magnitudes.topk(k, dim=-1).indices
        mask = torch.zeros_like(adj)
        for ix,i in enumerate(topk):
           mask[ix] =  mask[ix].index_fill(1,i,1)
           mask[ix] =  mask[ix].index_fill(0,i,1)    
        mask = mask.bool()
        adj = adj.masked_fill(~mask,0)

        tmp = self.self_attn(x, adj)
        # tmp_f = self.self_attn2(x,simadj)
        
      
        # tmp = self.alpha * tmp_f + (1 - self.alpha) * tmp_t
        
        if self.norm:
            tmp = torch.sqrt(F.relu(tmp)) - torch.sqrt(F.relu(-tmp))  # power norm
            tmp = F.normalize(tmp)  # l2 norm

        x = x + self.linear2(tmp)
        
      
        x = self.norm(x).permute(0, 2, 1)
        # x = self.dropout1(F.gelu(self.linear1(x)))            
        return x
    # def adj(self, x, seq_len=None):
    #     # similarty adj
    #     soft = nn.Softmax(1)
    #     x2 = x.matmul(x.permute(0, 2, 1))  # B*T*T
    #     x_norm = torch.norm(x, p=2, dim=2, keepdim=True)  # B*T*1

    #     x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
    #     x2 = x2 / (x_norm_x + 1e-20)
    #     output = torch.zeros_like(x2)
    #     if seq_len is None:
    #         for i in range(x.shape[0]):
    #             tmp = x2[i]
    #             adj2 = tmp
    #             adj2 = F.threshold(adj2, 0.5, 0)
    #             adj2 = soft(adj2)
                
    #             adj2 = F.threshold(adj2, 0.005, 0)
    #             output[i] = adj2
    #     else:
    #         # Alternatively, use only fixed-length sequences
    #         for i in range(len(seq_len)):
    #             tmp = x2[i, :seq_len[i], :seq_len[i]]
    #             adj2 = tmp
    #             adj2 = F.threshold(adj2, 0.5, 0)
    #             adj2 = soft(adj2)
       
    #             adj2 = F.threshold(adj2, 0.005, 0)
    #             output[i, :seq_len[i], :seq_len[i]] = adj2

    #     return output


def MILAlign(x_v,x_t,logit_scale,label,seq_len,device):
    '''

    Args:
        x_v: [b,seqlen,512]
        x_t: [cls_num,512]

    Returns:similarity [b,cls_num]

    '''
    vFeature=x_v
    tFeature=x_t

    vFeature = vFeature / vFeature.norm(dim=-1, keepdim=True)
    tFeature = tFeature / tFeature.norm(dim=-1, keepdim=True)
    #logits = logit_scale*vFeature @ tFeature.type(vFeature.dtype).t()
    if len(tFeature.shape) == 2:
        logits = logit_scale*vFeature @ tFeature.type(vFeature.dtype).t()
              #[b,seqlen,cls_num]
        #print(logits.shape)
        # get the similarity of topk segment 
            #video_logits = logits.topk(k=5,dim=1).values.mean(dim=1)
        video_logits = torch.zeros(0).to(device)
        # get top of 16 prompts
        # logits = logits.view(logits.shape[0],logits.shape[1],-1,16)
        # logits = logits.topk(k=1,dim=3)[0].squeeze(-1)
        for i in range(logits.shape[0]):
            if label[i] == 0:
                #normal then top-1 ,
                #  this k=seqlen/16+1
                tmp, _ = torch.topk(logits[i][:seq_len[i]], k=1,dim=0, largest=True)
                tmp = tmp.mean(dim=0).unsqueeze(0)
            else:
                tmp, _ = torch.topk(logits[i][:seq_len[i]], k=int(seq_len[i]//16+1),dim=0, largest=True)
                tmp = tmp.mean(dim=0).unsqueeze(0)
            video_logits = torch.cat((video_logits, tmp))


            # [b,cls_num]
        #print(logits.shape)
    elif len(tFeature.shape) == 3:
        logits = logit_scale*vFeature @ tFeature.type(vFeature.dtype).permute(0,2,1)
         # get top of 16 prompts
        # logits = logits.view(logits.shape[0],logits.shape[1],-1,16)
        # logits = logits.topk(k=1,dim=3)[0].squeeze(-1)
        video_logits = torch.zeros(0).to(device)
        for i in range(logits.shape[0]):
            if label[i] == 0:
                tmp, _ = torch.topk(logits[i, :seq_len[i]], k=1, largest=True, dim=0)
            else:
                tmp, _ = torch.topk(logits[i, :seq_len[i]], k=int(seq_len[i] // 16 + 1), largest=True, dim=0)
            video_logits = torch.cat([video_logits, torch.mean(tmp, 0, keepdim=True)], dim=0)



    else:
        print("wrong dim!")
        exit(-1)
    
    return video_logits

def CLAS(logits, label, seq_len, criterion,device='cpu'):  
    logits = logits.squeeze()
    ins_logits = torch.zeros(0).to(device)  # tensor([])
    for i in range(logits.shape[0]):
        if label[i] == 0:
            tmp, _ = torch.topk(logits[i][:seq_len[i]], k=1, largest=True)

            #tmp, _ = torch.topk(logits[i][:seq_len[i]], k=int(seq_len[i]), largest=True)
            
        else:
            tmp, _ = torch.topk(logits[i][:seq_len[i]], k=int(seq_len[i]//16+1), largest=True)
        tmp = torch.mean(tmp).view(1)
        ins_logits = torch.cat((ins_logits, tmp))

    clsloss = criterion(ins_logits, label)
    return clsloss


 
class plovad(nn.Module):
    def __init__(self, cfg):
        super(plovad, self).__init__()
        device = f'npu:{cfg.device}'
        self.TM = TemporalModule(cfg,cfg.visual_width,cfg.head_num, cfg.dropout_gat,cfg.gamma, cfg.bias,device)
       
        ###########ablation experiment：transformer
        # self.temporalModelling = TemporalModelling(width=512, layers=2, heads=8, dropout=0.0)
        ##############################

        self.lamda = cfg.lamda

        self.device = device
        # notice to frozen its parameters
        self.clipmodel, _ = clip.load('ViT-B/16', device=self.device, jit=False) 
        for paramclip in self.clipmodel.parameters():
            paramclip.requires_grad = False
        # detector to [b,seqlen,1]
        self.classifier = nn.Sequential(
                nn.Conv1d(512, cfg.cls_hidden, kernel_size=1, padding=0),
                nn.GELU(),
                nn.Conv1d(cfg.cls_hidden,1,kernel_size=1,padding=0)
        ) 

        self.mlp1 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(512, 512 * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(512 * 4, 512))
        ]))   
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / cfg.temp))
       
        # self.apply(weight_init)
        self.has_feature_input = cfg.has_feature_input
        self.temporal = cfg.temporal
        self.preprompt = cfg.preprompt
  
        self.promptpath = cfg.token_feat
        self.prefix = cfg.prefix
        self.postfix = cfg.postfix
        li = list(open(cfg.clslist))
        clslist = [i.strip().lower() for i in li]
        self.clslist = clslist
        self.embedding = torch.nn.Embedding(77, 512)
        self.fixed_prompt = cfg.fixed_prompt
        self.norm = nn.LayerNorm(512)
        self.std_init = cfg.std_init
        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.embedding.weight, std=self.std_init)
        #torch_init.xavier_uniform_(self.embedding.weight)

    def encode_learnable_prompt(self, text):
        word_tokens = clip.tokenize(text).to(self.device)
        word_embedding = self.clipmodel.encode_token(word_tokens)
        text_embeddings = self.embedding(torch.arange(77).to(self.device)).unsqueeze(0).repeat([len(text), 1, 1])
        text_tokens = torch.zeros(len(text), 77).to(self.device)

        for i in range(len(text)):
            ind = torch.argmax(word_tokens[i], -1)
            text_embeddings[i, 0] = word_embedding[i, 0]
            text_embeddings[i, self.prefix + 1: self.prefix + ind] = word_embedding[i, 1: ind]
            text_embeddings[i, self.prefix + ind + self.postfix] = word_embedding[i, ind]
           ## add xct
            text_tokens[i, 0] = word_tokens[i, 0]
            text_tokens[i, self.prefix + 1: self.prefix + ind] = word_tokens[i, 1: ind]
            ##
            text_tokens[i, self.prefix + ind + self.postfix] = word_tokens[i, ind]

        text_features = self.clipmodel.encode_text(text_embeddings, text_tokens)

        return text_features

    def fixed_learnable_prompt(self, text):
        text = ['a video from a CCTV camera of a '+i for i in text]
        
        word_tokens = clip.tokenize(text).to(self.device)
        word_embedding = self.clipmodel.encode_token(word_tokens)
        text_features = self.clipmodel.encode_text(word_embedding,word_tokens)

        return text_features
    def forward(self, x, seq_len=None):
        
        #video feature
        if self.has_feature_input:
            x_v = x
        else: 
            #directly from CLIP image encoder
            pass
        if self.temporal:
            x_v = self.TM(x_v, seq_len) #in:[b,t,512];out:[b,512,t]
           
            ####ablation experiment：test transformer#####
            # x_v = self.temporalModelling(x_v).permute(0,2,1)
            ################################
        else:
            x_v = x_v.permute(0,2,1)
        logits = self.classifier(x_v)
        logits = logits.permute(0, 2, 1)
        logits = torch.sigmoid(logits)
        vFeature = x_v.permute(0,2,1)

      
        t_feature_pre = torch.from_numpy(np.load(self.promptpath)).to(self.device)
        if not self.fixed_prompt: #learnable prompt
            t_feature_le = self.encode_learnable_prompt(self.clslist)
        else: 
            t_feature_le = self.fixed_learnable_prompt(self.clslist)

            # encode text
           
                #  text embedding from prompting: base on the input cls_dict
                # embedding order follows the values of cls_name(to match the multi_label(id of cls))
     
        # return logits, vFeature,t_feature_pre,t_feature_le
        
        ## +visual feature
        logits_attn = logits.permute(0, 2, 1)
        visual_attn = logits_attn @ vFeature
        visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
        visual_attn = visual_attn.expand(visual_attn.shape[0], t_feature_pre.shape[0], visual_attn.shape[2])
        text_features = t_feature_pre.unsqueeze(0)
        text_features = text_features.expand(visual_attn.shape[0], text_features.shape[1], text_features.shape[2])
      
        t_feature_pre = text_features + visual_attn

        return logits, vFeature,t_feature_pre,t_feature_le
    
    def forward_loss(self, x, text_labels, seq_len):
        multi_label = torch.argmax(text_labels, dim=1)
        bs = x.shape[0]
        nlabel = torch.zeros(bs//2)
        alabel = torch.ones(bs//2)
        label = torch.cat([nlabel, alabel], dim=0).to(x.device)

        logits, v_feat,t_feat_pre,t_feat_le = self.forward(x)
        logit_scale = self.logit_scale.exp()
        v2t_logits_le = MILAlign(v_feat,t_feat_le,logit_scale,label,seq_len, x.device)
        #cross entropy of category label
        xentropy = torch.nn.CrossEntropyLoss()
        loss2 =  xentropy(v2t_logits_le, multi_label) 

        #MIL bce
        criterion = torch.nn.BCELoss()
        loss1 = CLAS(logits, label, seq_len, criterion, x.device)

        loss = loss1 + self.lamda * loss2 

        return loss
    
    def forward_test(self, x, seq_len=None):
        #video feature
        if self.has_feature_input:
            x_v = x
        else: 
            #directly from CLIP image encoder
            pass
        if self.temporal:
            x_v = self.TM(x_v, seq_len) #in:[b,t,512];out:[b,512,t]
           
            ####ablation experiment：test transformer#####
            # x_v = self.temporalModelling(x_v).permute(0,2,1)
            ################################
        else:
            x_v = x_v.permute(0,2,1)
        logits = self.classifier(x_v)
        logits = logits.permute(0, 2, 1)
        logits = torch.sigmoid(logits)

        return logits
       
    


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='VAD')
    args = parser.parse_args()
    cfg = build_config('ucf')

    model = Model(cfg)
    x = torch.randn(128,200,512)
    li = list(open("/home/ma-user/work/VadCLIP/src/models/PLOVAD/src/list/prompt/ucf_cls.txt"))
    clslist = [i.strip().lower() for i in li]
    print(clslist)
    logits, x_v,t_feature_pre,t_feature_le = model(x,seq_len=200,clslist=clslist)
    print(model)
    print(logits.shape,x_v.shape)