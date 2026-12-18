from pathlib import Path

import pandas as pd
import torch

from src.logger.utils import plot_spectrogram, plot_std_map, plot_freq_std
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer
import torch.nn.functional as F
from src.metrics.calculate_metrics import calculate_all_metrics


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """
    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)

        initial_wav = batch['wav_lr']
        target_wav = batch['wav_hr']
        initial_sr = self.config.datasets.train.initial_sr
        target_sr = self.config.datasets.train.target_sr

        candidates = []

        if self.is_train:
            self.gen_optimizer.zero_grad()  

        K = self.exploration
        Fr = self.model.generator.freq_split
        generator_loss = 0
        best_rec_loss = None
        best_mmok_loss = None
        opt_noises = None
        opt_mmok_noises = None
        mean_rec_loss = 0

        for disc_name in self.model.discriminators.keys():    
            batch[f"{disc_name}_feats_loss"] = 0
            batch[f"{disc_name}_gen_adv_loss"] = 0

        batch["noises"] = []

        if self.use_mmok:
            with torch.no_grad():
                wav_mmok, _ = self.model.generator(initial_wav, initial_sr, target_sr, **batch)
                if target_wav.shape != wav_mmok.shape:
                    wav_mmok = torch.stack([F.pad(wav, (0, target_wav.shape[2] - wav_mmok.shape[2]), value=0) for wav in wav_mmok])     

        for band in range(Fr):
            batch["nuwave_count"] = band + 1
            opt_noises = None
            opt_mmok_noises = None
            for iter in range(K): # exploration
                if not self.use_adversarial or iter < K - 1:
                    with torch.no_grad():
                        wav_fake, cur_noises = self.model.generator(initial_wav, initial_sr, target_sr, **batch)
                else:
                    wav_fake, cur_noises = self.model.generator(initial_wav, initial_sr, target_sr, **batch)

                if target_wav.shape != wav_fake.shape:
                    wav_fake = torch.stack([F.pad(wav, (0, target_wav.shape[2] - wav_fake.shape[2]), value=0) for wav in wav_fake])

                edge = initial_sr / target_sr
                freq_low = edge #+ (1 - edge) * band / F
                freq_low = 0
                freq_high = edge + (1 - edge) * (band + 1) / Fr

                if iter == 0:
                    opt_noises = [noise.detach().clone() for noise in cur_noises]
                    opt_mmok_noises = [noise.detach().clone() for noise in cur_noises]
                    best_rec_loss = self.criterion.exploration_reconstruction_loss(wav_fake.detach(), target_wav, split=self.time_split, freq_low=freq_low, freq_high=freq_high)
                    if self.use_mmok:
                        best_mmok_loss = self.criterion.exploration_reconstruction_loss(wav_fake.detach(), wav_mmok, split=self.time_split, freq_low=freq_low, freq_high=freq_high)
                    if band == Fr - 1:
                        mean_rec_loss += best_rec_loss.mean().detach().item()
                else:
                    cur_rec_loss = self.criterion.exploration_reconstruction_loss(wav_fake.detach(), target_wav, split=self.time_split, freq_low=freq_low, freq_high=freq_high)
                    if self.use_mmok:
                        cur_mmok_loss = self.criterion.exploration_reconstruction_loss(wav_fake.detach(), wav_mmok, split=self.time_split, freq_low=freq_low, freq_high=freq_high)
                    if band == Fr - 1:
                        mean_rec_loss += cur_rec_loss.mean().detach().item()

                    opt_mask = cur_rec_loss < best_rec_loss
                    best_rec_loss[opt_mask] = cur_rec_loss[opt_mask]
                    if self.use_mmok:
                        mmok_mask = cur_mmok_loss < best_mmok_loss
                        best_mmok_loss[mmok_mask] = cur_mmok_loss[mmok_mask]

                    if self.time_split > 1:
                        T = opt_noises[0].shape[-1]
                        q, r = divmod(T, self.time_split)
                        chunk_sizes = torch.tensor([q + (j < r) for j in range(self.time_split)], device=opt_mask.device)

                        mask_t = torch.repeat_interleave(opt_mask, chunk_sizes, dim=1, output_size=T)
                        if self.use_adversarial:
                            mask_mmok_t = torch.repeat_interleave(mmok_mask, chunk_sizes, dim=1, output_size=T)

                        for i, (old_noise, cur_noise) in enumerate(zip(opt_noises, cur_noises)):
                            mask = mask_t.reshape(mask_t.shape[0], *([1] * (old_noise.ndim - 2)), T)
                            opt_noises[i] = torch.where(mask, cur_noise, old_noise)
                        if self.use_mmok:
                            for i, (old_noise, cur_noise) in enumerate(zip(opt_mmok_noises, cur_noises)):
                                mask = mask_mmok_t.reshape(mask_t.shape[0], *([1] * (old_noise.ndim - 2)), T)
                                opt_mmok_noises[i] = torch.where(mask, cur_noise, old_noise)

                    else:
                        for i in range(len(opt_noises)):
                            opt_noises[i][opt_mask] = cur_noises[i][opt_mask]
                            if self.use_mmok:
                                opt_mmok_noises[i][mmok_mask] = cur_noises[i][mmok_mask]

                if band == Fr - 1:
                    candidates.append(wav_fake.detach())
                    if self.use_adversarial and iter == K - 1:
                        gan_sample = wav_fake

            batch["noises"].extend(opt_noises)  

        if self.use_adversarial: # generator adversarial backwards
            for disc_name, disc in self.model.discriminators.items():
                _, gt_feats, fake_out, fake_feats = disc(target_wav, gan_sample, **batch)
                adv_loss, feats_loss, gan_loss = self.criterion.exploration_adversarial_loss(gt_feats, fake_out, fake_feats)
        
                batch[f"{disc_name}_feats_loss"] += feats_loss.detach().item()
                batch[f"{disc_name}_gen_adv_loss"] += adv_loss.detach().item()
                generator_loss += gan_loss

        # batch["noises"] = opt_noises
        wav_fake, _ = self.model.generator(initial_wav, initial_sr, target_sr, **batch)
        if target_wav.shape != wav_fake.shape:
            wav_fake = torch.stack([F.pad(wav, (0, target_wav.shape[2] - wav_fake.shape[2]), value=0) for wav in wav_fake])
        best_rec_loss = self.criterion.exploration_reconstruction_loss(wav_fake, target_wav)

        if self.use_mmok:
            batch["noises"] = opt_mmok_noises
            wav_pull, _ = self.model.generator(initial_wav, initial_sr, target_sr, **batch)
            if target_wav.shape != wav_pull.shape:
                wav_pull = torch.stack([F.pad(wav, (0, target_wav.shape[2] - wav_pull.shape[2]), value=0) for wav in wav_pull])
            best_pull_loss = self.criterion.exploration_reconstruction_loss(wav_pull, wav_mmok)

        generator_loss += best_rec_loss.mean()
        if self.use_mmok:
            generator_loss -= best_pull_loss.mean()

        batch["best_reconstruction_loss"] = best_rec_loss.mean().detach().item()
        batch["mean_reconstruction_loss"] = mean_rec_loss / K
        batch["generator_loss"] = generator_loss.detach().item()

        if self.is_train:
            generator_loss.backward()
            self._clip_grad_norm(self.model.generator)
            self.gen_optimizer.step()
            if self.use_adversarial:
                self.disc_optimizer.zero_grad()

        for disc_name in self.model.discriminators.keys():      
            batch[f"{disc_name}_disc_adv_loss"] = 0
    
        if self.use_adversarial:
            disc_loss = 0
            for disc_name, disc in self.model.discriminators.items():
                gt_out, _, fake_out, _ = disc(target_wav, candidates[0].detach())
                gt_loss, fake_loss = self.criterion.exploration_discriminator_loss(gt_out, fake_out)
                disc_loss += gt_loss + fake_loss

                batch[f"{disc_name}_disc_adv_loss"] += gt_loss.detach().item() + fake_loss.detach().item()

            if self.is_train:
                for _, disc in self.model.discriminators.items():
                    disc_loss.backward()
                    self._clip_grad_norm(disc)    
                self.disc_optimizer.step()

        batch["spec_gt"] = self.create_spec(target_wav.squeeze(1))
        batch["spec_fake"] = self.create_spec(candidates[0].squeeze(1))
        batch["generated_wav"] = candidates[0]
        batch["noises"] = []

        if not self.is_train:
            S = self.std_estimation
            if S < K:
                samples = candidates[:S]
            else:
                samples = candidates.copy() # mix of exploration samples and new ones (only in val now)
                for _ in range(S - K):
                    wav_fake = self.model.generator(initial_wav, initial_sr, target_sr, **batch)[0]
                    if target_wav.shape != wav_fake.shape:
                        wav_fake = torch.stack([F.pad(wav, (0, target_wav.shape[2] - wav_fake.shape[2]), value=0) for wav in wav_fake])
                    samples.append(wav_fake)

            batch["samples"] = samples

        for loss_name in batch.keys():
            if not loss_name.endswith("loss"):
                continue
            metrics.update(loss_name, batch[loss_name])

        if not self.is_train:
            _, std_maps = calculate_all_metrics(batch['generated_wav'], batch['wav_hr'], self.metrics["inference"], self.config.datasets.val.initial_sr, self.config.datasets.val.target_sr, **batch)
            batch["std_maps"] = std_maps

        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        if mode == "train": 
            self.log_spectrogram(batch_idx, partition='train', **batch)
            self.log_audio(batch_idx, partition='train', **batch)

        else:
            self.log_spectrogram(batch_idx, partition='val', **batch)
            self.log_audio(batch_idx, partition='val', **batch)
            self.log_std_maps(batch_idx, partition='val', **batch)


    def log_audio(self, batch_idx, wav_lr, wav_hr, generated_wav, partition, **batch):
        actual_batch_size = min(self.config.dataloader.val.batch_size, len(wav_lr))
        for i in range(actual_batch_size):
            self.writer.add_audio(f"initial_wav_lr_{batch_idx}_{i}", wav_lr[i][:, :batch['initial_len_lr'][i]], self.config.datasets.val.initial_sr)
            self.writer.add_audio(f"initial_wav_hr_{batch_idx}_{i}", wav_hr[i][:, :batch['initial_len_hr'][i]], self.config.datasets.val.target_sr)
            self.writer.add_audio(f"generated_wav_{batch_idx}_{i}", generated_wav[i][:, :batch['initial_len_hr'][i]], self.config.datasets.val.target_sr)
            

    def log_spectrogram(self, batch_idx, partition, **batch):
        actual_batch_size = min(self.config.dataloader.val.batch_size, len(batch["spec_gt"]))
        for i in range(actual_batch_size):
            image_spec = plot_spectrogram(batch["spec_gt"][i].detach().cpu())
            self.writer.add_image(f"{batch_idx}_{i}_spectrogram_real_hr", image_spec)
            
            image_spec = plot_spectrogram(batch["spec_fake"][i].detach().cpu())
            self.writer.add_image(f"{batch_idx}_{i}_spectrogram_fake_hr", image_spec)

    def log_std_maps(self, batch_idx, partition, **batch):
        actual_batch_size = min(self.config.dataloader.val.batch_size, len(batch["spec_gt"]))
        for i in range(actual_batch_size):
            std_map = plot_std_map(batch["std_maps"].detach().cpu())
            self.writer.add_image(f"{batch_idx}_{i}_std_map", std_map)
            std_freq = plot_freq_std(batch["std_maps"].mean(-1).detach().cpu())
            self.writer.add_image(f"{batch_idx}_{i}_std_freq", std_freq)
        